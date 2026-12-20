"""Measure sensitivity to recurring views using screened training dates only."""
import argparse
from collections import Counter
from datetime import UTC, datetime
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from coat_ridge import CONFIG as RIDGE, predict
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import NAMES, digest
from replay_inputs import cached_matrix, read_crops
from reviewed_dataset import save, snapshot
from visibility_audit import flags

CONFIG = dict(width=16, shifts=1, minimum_sd=12, correlation=.85, aspect_factor=1.3)


def similarities(images, aspects, check):
    """Maximum zero-mean luminance correlation over nine small translations."""
    import numpy as np
    n = len(images)
    width = CONFIG["width"]
    a = np.asarray(aspects, float)
    if (not 1 <= n <= 320 or images.shape != (n, width, width) or a.shape != (n,)
            or not np.isfinite(images).all() or not np.isfinite(a).all() or (a <= 0).any()):
        raise ValueError("Invalid thumbnails")
    def normalize(block):
        x = block.reshape(n, -1).astype(float)
        x -= x.mean(axis=1, keepdims=True)
        x[x.std(axis=1) < CONFIG["minimum_sd"]] = 0
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1)
    result = np.zeros((n,n))
    # The transpose supplies the other four displacements.
    for dx, dy in ((0,0),(1,0),(0,1),(1,1),(-1,1)):
        check()
        x, y = max(dx,0), max(dy,0)
        w, h = width-abs(dx), width-abs(dy)
        first = normalize(images[:,y:y+h,x:x+w])
        second = normalize(images[:,y-dy:y-dy+h,x-dx:x-dx+w])
        np.maximum(result, first @ second.T, out=result)
    result = np.maximum(result, result.T)
    result[np.maximum.outer(a,a) > CONFIG["aspect_factor"] * np.minimum.outer(a,a)] = 0
    np.fill_diagonal(result, 0)
    return result


def select(rows, day, edges, mode):
    if mode not in ("baseline", "exclude", "thin") or any(r["split"] != "train" for r in rows):
        raise ValueError("Training dates only")
    test = [i for i,r in enumerate(rows) if r["day"] == day]
    if not test:
        raise ValueError("Missing query day")
    related = {(k, rows[i][k]) for k in ("session", "related_group") for i in test}
    fit = [i for i,r in enumerate(rows) if r["day"] != day
           and all((k,r[k]) not in related for k in ("session","related_group"))]
    if mode == "exclude":
        fit = [i for i in fit if not edges[i,test].any()]
    if mode == "thin":
        keep = []
        for i in sorted(fit, key=lambda i: (rows[i]["captured_utc"], rows[i]["id"])):
            if not any(rows[i]["label"] == rows[j]["label"] and edges[i,j] for j in keep):
                keep.append(i)
        fit = sorted(keep)
    return fit, test


def replay(rows, vectors, geometry, edges, mode, check):
    models, sizes, predictions = {}, {}, [None]*len(rows)
    for day in sorted({r["day"] for r in rows}):
        check()
        fit, test = select(rows, day, edges, mode)
        sizes[day] = len(fit)
        models[day], guesses = predict([rows[i] for i in fit], vectors[fit], vectors[test],
                                      [geometry[i] for i in test])
        for i,guess in zip(test, guesses, strict=True):
            predictions[i] = guess
    counts = {}
    for key in ("retrieval","daily","agreement"):
        totals = Counter()
        per_goat = {name:Counter() for name in NAMES}
        for row,p in zip(rows,predictions,strict=True):
            label = row["label"]
            claim = p[key]
            verdict = "withheld" if not claim else "correct" if claim[0]==label else "wrong"
            totals[verdict] += 1
            if label in per_goat:
                per_goat[label][verdict] += 1
            if verdict == "wrong":
                per_goat[claim[0]]["false_claims"] += 1
        counts[key] = dict(totals=totals, per_goat=per_goat)
    return dict(models=models, sizes=sizes, predictions=predictions, counts=counts)


def unchanged(frozen, current):
    """Permit only additional reserved observations outside the frozen replay."""
    def header(manifest):
        return {k:v for k,v in manifest.items() if k not in ("samples","dataset_version")}
    ids = {s["id"] for s in frozen["samples"]}
    retained = [s for s in current["samples"] if s["id"] in ids or s["split"] != "holdout"]
    return header(frozen) == header(current) and frozen["samples"] == retained


def run(store, folder, check, stage):
    start = time.monotonic()
    revision = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest = load("manifest")
    gallery,_ = partition(manifest, load("similarity"))
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest, snapshot(store, days, "America/Denver")):
            raise ValueError("Changed reviews")
    verify()
    import numpy as np
    meta = dict(version=manifest["dataset_version"], selection=digest(gallery), config=CONFIG,
                revision=revision, seed=None)
    if stage == "scan":
        from PIL import Image
        images, aspects = [], []
        for _,raw in read_crops(store,gallery,check):
            with Image.open(BytesIO(raw), formats=["PNG"]) as image:
                aspects.append(image.width/image.height)
                images.append(np.asarray(image.convert("L").resize((CONFIG["width"],)*2,
                                                                     Image.Resampling.BILINEAR)))
        scores = similarities(np.stack(images), aspects, check)
        pairs, summary = [], Counter()
        for i,j in zip(*np.where(np.triu(scores,1) >= CONFIG["correlation"]), strict=True):
            a,b = gallery[i],gallery[j]
            kind = ("cross_day" if a["day"] != b["day"] else
                    "cross_session" if a["session"] != b["session"] else "same_session")
            summary[kind + ("_same" if a["label"] == b["label"] else "_different")] += 1
            pairs.append([int(i),int(j),float(scores[i,j])])
        report = dict(pairs=pairs,summary=summary)
    else:
        scan = load("recurring-scan")
        if scan.pop("checksum") != digest(scan) or scan["metadata"] != meta:
            raise ValueError("Changed recurring-view inputs")
        edges = np.zeros((len(gallery),len(gallery)),bool)
        for i,j,_ in scan["pairs"]:
            edges[i,j] = edges[j,i] = True
        prior = load("coat-ridge")
        with store.connect() as db:
            records = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",
                                               (r["id"],)).fetchone()[0]) for r in gallery]
        if (prior["version"] != meta["version"] or prior["selection"] != meta["selection"]
                or prior["config"] != RIDGE or prior["geometry"] != digest(records)):
            raise ValueError("Mismatched baseline")
        with (folder/"proposal-gallery.f64").open("rb") as source:
            vectors = cached_matrix(source.read(320*630*8+1),len(gallery),prior["feature_sha256"])
        report = replay(gallery, vectors, flags(records), edges, stage, check)
        if stage == "baseline":
            if any(digest(report[k]) != digest(prior["folds"][k]) for k in ("models","predictions")):
                raise ValueError("Baseline differs")
        else:
            baseline = load("recurring-baseline")
            if (baseline.pop("checksum") != digest(baseline) or baseline["metadata"] != meta
                    or baseline["scan"] != digest(scan)):
                raise ValueError("Need reproduced baseline")
        report.update(scan=digest(scan), features=prior["feature_sha256"], ridge=RIDGE)
    verify()
    report.update(metadata=meta, stage=stage, timestamp=datetime.now(UTC).isoformat(),
                  elapsed_s=round(time.monotonic()-start,3))
    save(folder/("recurring-"+stage+".json"),report | dict(checksum=digest(report)))
    print(stage, report.get("summary") or {k:v["totals"] for k,v in report.get("counts",{}).items()},
          report.get("sizes",{}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("stage",choices=("scan","baseline","thin","exclude"))
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.folder,check,args.stage)
