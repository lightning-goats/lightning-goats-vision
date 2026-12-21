"""Cross-day retrieval on reviewed training crops only. No deployment artifact."""

import argparse
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from dashboard import ROOT, Store
from fit_guard import diagnostic
from replay_inputs import check_budget, read_crops, save_gallery
from recognition import NAMES, digest, score_predictions, split_membership
from reviewed_dataset import FEATURE_VERSION, save, snapshot


def pixels(png):
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(png), formats=["PNG"]) as image:
        w,h = image.size
        inner = image.crop((w//8,h//8,w-w//8,h-h//8)).convert("RGB")
        rgb = np.asarray(inner.resize((48,48), Image.Resampling.BOX),dtype=float)
        grid = np.asarray(inner.resize((8,8), Image.Resampling.BOX),dtype=float)
    return rgb, grid


def describe(png):
    rgb,grid = pixels(png)
    result = coat_features(rgb)
    import numpy as np
    flat = np.concatenate([grid,255-grid]).ravel()
    return dict(grid=flat/np.linalg.norm(flat), **result)


def coat_features(rgb, *, omit_corners=False, mask=None):
    import numpy as np
    light = rgb.mean(axis=2)
    def hist(values, bins):
        if not values.size:
            raise ValueError("Empty feature band")
        counts = np.bincount(values.astype(int).ravel(), minlength=bins)
        return np.sqrt(counts/values.size)

    # Pool across width so the descriptor survives a left/right change of pose.
    colors, patterns = [], []
    if mask is not None and (omit_corners or mask.shape!=light.shape or mask.dtype!=np.bool_):
        raise ValueError("Expected one boolean sampling mask")
    if omit_corners:
        y,x = np.indices(light.shape)
        mask = ((x>=8)&(x<40)) | ((y>=8)&(y<40))
    for i,strip in enumerate(np.split(rgb,3)):
        if mask is not None:
            strip = strip[mask[16*i:16*(i+1)]]
        colors.extend(hist(channel//16,16) for channel in np.moveaxis(strip,-1,0))
    for radius in (1,3,6):
        center = light[radius:-radius,radius:-radius]
        edge = len(center)
        neighbors = np.stack([light[y:y+edge,x:x+edge] for y in (0,radius,2*radius)
                              for x in (0,radius,2*radius) if (x,y)!=(radius,radius)])
        # Number of neighbors markedly brighter or darker than the center.
        delta = neighbors-center
        codes = (delta>12).sum(axis=0)*9 + (delta < -12).sum(axis=0)
        if mask is not None:
            # All nine sampled points must be inside the retained region.
            valid = np.logical_and.reduce([mask[y:y+edge,x:x+edge]
                         for y in (0,radius,2*radius) for x in (0,radius,2*radius)])
            patterns.extend(hist(band[keep],81) for band,keep in
                            zip(np.split(codes,2),np.split(valid,2),strict=True))
        else:
            patterns.extend(hist(band,81) for band in np.split(codes,2))
    def unit(values):
        flat = np.concatenate(values).ravel()
        return flat/np.linalg.norm(flat)
    color, texture = unit(colors), unit(patterns)
    return dict(color=color, texture=texture,
                combined=unit([color,texture]))


def consensus(similarities, labels, sessions, guesses, k):
    """Require k different receipts ahead of the nearest contrary example."""
    import numpy as np
    votes = []
    for scores, name in zip(similarities,guesses,strict=True):
        contrary = scores[labels != name].max(initial=-np.inf)
        support = (labels == name) & (scores > contrary) & np.isfinite(scores)
        votes.append(len(set(sessions[support])) >= k)
    return np.asarray(votes)


def trials(labels, guesses, margins, eligible):
    results = []
    for threshold in (0,.005,.01,.02,.04,.08):
        claimed = eligible & (margins > threshold)
        correct = claimed & (guesses == labels)
        results.append(dict(margin=threshold, correct=int(correct.sum()),
            wrong=int(claimed.sum()-correct.sum()), abstained=int((~claimed).sum()),
            per_goat={name:dict(correct=int((correct & (labels==name)).sum()),
                                false_claims=int((claimed & ~correct & (guesses==name)).sum()))
                      for name in NAMES}))
    return results


def review_cases(samples, guesses, margins, eligible, similarities):
    """Preserve wrong claims first and include the nearest reference for inspection."""
    import numpy as np
    rows = []
    matches = {}
    for i,sample in enumerate(samples):
        shown = str(guesses[i]) if eligible[i] and margins[i] > .02 else "Abstain"
        rows.append((sample,shown,True))
        if shown != "Abstain" and shown != sample["label"]:
            candidates = [j for j,s in enumerate(samples) if s["label"]==shown
                          and s["day"]!=sample["day"] and np.isfinite(similarities[i,j])]
            nearest = max(candidates,key=lambda j:similarities[i,j])
            matches[sample["id"]] = (samples[nearest]["id"],float(margins[i]))
    rows.sort(key=lambda row: -matches.get(row[0]["id"],(None,-1))[1])
    result = score_predictions(rows)
    for failure in result["failures"]:
        if failure["crop_id"] in matches:
            ref,gap = matches[failure["crop_id"]]
            failure.update(reference_id=ref, margin=round(gap,5))
    for entry in result["per_goat"].values():
        entry["detection_recall"] = None
    result.update(split="training-day retrieval",synthetic=False,
                  evaluation_set=digest(sorted((s["id"],s["label"],s["day"]) for s in samples)))
    return result


def publish_comparison(store, report, *, method_id="coat"):
    label,recipe = {
        "coat": ("","coat_probe.py on the screened export, combined color and texture"),
        "backbone": ("Frozen detector · ","backbone_probe.py on the screened export, stages 4, 6 and 8"),
        "fusion": ("Coat + detector · ","backbone_probe.py --fuse on the screened export, equal weights"),
    }[method_id]
    method = report["scores"]["combined"]
    records = []
    for k,title in (("0","Nearest example"),("3","Three matching receipts")):
        options = method["trials"] if k=="0" else method["agreement"][k]
        row, = (trial for trial in options if trial["margin"] == .02)
        metrics = method["reviews"][k]
        if (row["margin"] != .02 or row["correct"] != sum(r["correct"] for r in metrics["per_goat"].values())
                or row["wrong"] != sum(r["named"]-r["correct"] for r in metrics["per_goat"].values())):
            raise ValueError("Review counts differ from retrieval trial")
        key = method_id + "-" + digest([report["version"],report["revision"],k,metrics])[:20]
        record = dict(id=key,title="Training days · "+label+title+" · margin 0.02 · "+report["version"][:8],
            status="Training diagnostic",timestamp=report["timestamp"],revision=report["revision"],
            recipe=recipe+", margin 0.02",
            input="Training crops only · "+report["version"][:8],
            result=f'{row["correct"]} correct, {row["wrong"]} wrong, {row["abstained"]} abstained',
            decision="Private comparison only. No validation or final evaluation.",
            next="Inspect high-margin errors and compare the nearest reference crop.",recognition=metrics)
        records.append((key,json.dumps(record,allow_nan=False)))
    with store.connect() as db:
        db.executemany("INSERT OR IGNORE INTO experiments VALUES (?,?)",records)


def evaluate(samples, vectors, check, *, claims=None):
    import numpy as np
    if len(samples) != len(vectors) or not samples or any(s["split"]!="train" for s in samples):
        raise ValueError("Expected matching training inputs")
    sessions = np.array([s["session"] for s in samples])
    labels = np.array([s["label"] for s in samples])
    days = np.array([s["day"] for s in samples])
    if len(set(days)) < 2:
        raise ValueError("Need independent training dates")
    reports = {}
    for key in vectors[0]:
        check()
        x = np.stack([v[key] for v in vectors])
        if not np.isfinite(x).all():
            raise ValueError("Invalid features")
        # A single best match per identity, never from the query's recording day.
        similarities = x @ x.T
        similarities[days[:,None] == days[None,:]] = -np.inf
        scores = np.stack([similarities[:,labels==name].max(axis=1,initial=-np.inf)
                           for name in NAMES],axis=1)
        if not np.isfinite(scores).all():
            raise ValueError("Each identity needs another day")
        order = scores.argsort(axis=1)
        margins = np.diff(np.sort(scores,axis=1)[:,-2:],axis=1).ravel()
        guesses = np.array(NAMES)[order[:,-1]]
        agreements = {}
        reviews = {}
        if key == "combined":
            if claims is not None:
                claims["0"] = np.where(margins>.02, guesses, "Abstain").tolist()
            reviews["0"] = review_cases(samples,guesses,margins,np.ones(len(samples),bool),similarities)
        for k in (1,3,5):
            eligible = consensus(similarities,labels,sessions,guesses,k)
            if key == "combined" and k == 3:
                if claims is not None:
                    claims["3"] = np.where(eligible & (margins>.02), guesses, "Abstain").tolist()
                reviews["3"] = review_cases(samples,guesses,margins,eligible,similarities)
            agreements[str(k)] = trials(labels,guesses,margins,eligible)
        reports[key] = dict(trials=trials(labels,guesses,margins,True), agreement=agreements, reviews=reviews,
                            feature_sha256=sha256(x.tobytes()).hexdigest())
    return reports


def probe(store, manifest, audit, check, *, claims=None, gallery_out=None):
    if (audit["dataset_version"]!=manifest["dataset_version"] or audit["final"] is not False
            or audit["counts"]["cross_split"] or manifest["embedding_revision"]!=FEATURE_VERSION):
        raise ValueError("Invalid split audit")
    samples = [s for s in split_membership(manifest)["train"] if s["id"] not in audit["repeated_training"]]
    check_budget(len(samples),0)
    vectors = [describe(raw) for _,raw in read_crops(store,samples,check)]
    if gallery_out is not None:
        import numpy as np
        gallery_out.append(np.stack([v["combined"] for v in vectors]).tobytes())
    return dict(version=manifest["dataset_version"], support=dict(Counter(s["label"] for s in samples)),
                days=len(set(s["day"] for s in samples)), scores=evaluate(samples,vectors,check,claims=claims))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    parser.add_argument("--save-gallery",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        started = time.monotonic()
        config = json.loads((ROOT/"config.json").read_text())
        store = Store(ROOT/config["database"],config)
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        manifest = json.loads((args.folder/"manifest.json").read_text())
        def verify():
            check()
            if snapshot(store,days,"America/Denver") != manifest:
                raise ValueError("Reviews changed")
        verify()
        gallery = [] if args.save_gallery else None
        report = probe(store,manifest,json.loads((args.folder/"similarity.json").read_text()),check,
                       gallery_out=gallery)
        verify()
        if gallery is not None:
            save_gallery(args.folder/"proposal-gallery.f64",gallery[0],sum(report["support"].values()),
                         report["scores"]["combined"]["feature_sha256"])
            check()
        report.update(timestamp=datetime.now(UTC).isoformat(), elapsed_s=round(time.monotonic()-started,3),
                      revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip())
        save(args.folder/"coat-probe.json",report)
        publish_comparison(store, report)
        for key,method in report["scores"].items():
            print(key,[(t["margin"],t["correct"],t["wrong"]) for t in method["trials"]])


if __name__ == "__main__":
    main()
