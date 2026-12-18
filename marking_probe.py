"""Training-only vetoes for similar poses, using archived receipt and pixel data."""
from datetime import datetime, UTC
from hashlib import sha256
from io import BytesIO
import argparse
import json
from pathlib import Path
import subprocess

from coat_probe import describe, consensus
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import NAMES, digest, split_membership
from reviewed_dataset import save, snapshot
from visibility_audit import flags


def pale_detail(png):
    """Count pale pixels with dark surroundings, retaining the ends of a crop."""
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(png), formats=["PNG"]) as im:
        rgb = np.asarray(im.convert("RGB").resize((96,64), Image.Resampling.BOX), dtype=float)
    brightness = rgb.mean(axis=2)
    pale = (rgb.min(axis=2) >= 150) & (np.ptp(rgb,axis=2) <= 40)
    support = np.zeros_like(pale)
    for radius in (3,6,9):
        dark = np.pad(brightness < 90,radius)
        around = sum(dark[i:i+64,j:j+96].astype(np.uint8)
                     for i in (0,radius,2*radius) for j in (0,radius,2*radius)
                     if (i,j)!=(radius,radius))
        support |= around >= 5
    return int((support & pale).sum())


def spaced(stamps, gap):
    """Maximum number of time-separated receipts."""
    last = None
    count = 0
    for stamp in sorted(stamps):
        if last is None or stamp-last >= gap:
            count += 1
            last = stamp
    return count


def decisions(rows, vectors, marks, detail, check, *, queries=None, references=None):
    import numpy as np
    labels = np.array([s["label"] for s in rows])
    days = np.array([s["day"] for s in rows])
    sessions = np.array([s["session"] for s in rows])
    times = [datetime.fromisoformat(s["captured_utc"]).timestamp() for s in rows]
    x = np.stack(vectors)
    check()
    q = x if queries is None else np.stack(queries)
    if q.shape!=x.shape or not np.isfinite(q).all() or not np.isfinite(x).all():
        raise ValueError("Invalid retrieval vectors")
    similarities = q @ x.T
    similarities[days[:,None] == days[None,:]] = -np.inf
    scores = np.stack([similarities[:,labels==name].max(axis=1,initial=-np.inf)
                       for name in NAMES],axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("Insufficient independent days")
    guesses = np.array(NAMES)[scores.argmax(axis=1)]
    eligible = consensus(similarities,labels,sessions,guesses,3)
    margins = np.diff(np.sort(scores,axis=1)[:,-2:],axis=1).ravel()
    calls = []
    for i,name in enumerate(guesses):
        if not eligible[i] or margins[i]<=.02 or marks[i] & {"shape","covered"}:
            continue
        contrary = similarities[i,labels!=name].max()
        peers = np.flatnonzero((labels==name) & (similarities[i]>contrary))
        if references is not None:
            references[rows[i]["id"]] = [rows[j]["id"] for j in
                sorted(peers,key=lambda j:-similarities[i,j])]
        calls.append(dict(actual=str(labels[i]),shown=str(name),id=rows[i]["id"],detail=detail[i],
                          receipts=len(set(sessions[peers])), separated=spaced([times[j] for j in peers],3600),
                          days=len(set(days[peers]))))
    return calls


def summarize(calls):
    def totals(items):
        return {n:dict(correct=sum(c["shown"]==n and c["actual"]==n for c in items),
                       wrong=sum(c["shown"]==n and c["actual"]!=n for c in items)) for n in NAMES}
    return dict(baseline=totals(calls),hour=totals([c for c in calls if c["separated"]>=3]),
                two_days=totals([c for c in calls if c["days"]>=2]),
                pale=totals([c for c in calls if c["shown"]!="Nova" or c["detail"]>=5]))


def run(store, folder, check):
    days = json.loads((store.path.parent/"recording-days.json").read_text())
    manifest, audit, report, visibility = [json.loads((folder/name).read_text()) for name in
                       ("manifest.json","similarity.json","coat-probe.json","visibility.json")]
    def verify():
        check()
        if snapshot(store,days,"America/Denver") != manifest:
            raise ValueError("Reviews changed")
    verify()
    if (audit["final"] is not False or audit["counts"]["cross_split"] or
            manifest["dataset_version"]!=audit["dataset_version"] or
            any(r["version"]!=manifest["dataset_version"] for r in (report,visibility))):
        raise ValueError("Inconsistent reports")
    rows = [s for s in split_membership(manifest)["train"] if s["id"] not in audit["repeated_training"]]
    if len(rows)>256:
        raise ValueError("Probe limited to 256 samples")
    with store.connect() as db:
        records = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",(s["id"],)).fetchone()[0])
                   for s in rows]
    if digest(records)!=visibility["provenance"]:
        raise ValueError("Geometry changed")
    vectors, detail = [], []
    for i,s in enumerate(rows):
        if i%16==0:
            check()
        raw=store.crops.image(s["id"])
        if not raw or sha256(raw).hexdigest()!=s["id"]:
            raise ValueError("Crop changed")
        vectors.append(describe(raw)["combined"])
        detail.append(pale_detail(raw))
    if sha256(b"".join(v.tobytes() for v in vectors)).hexdigest()!=report["scores"]["combined"]["feature_sha256"]:
        raise ValueError("Descriptors changed")
    calls = decisions(rows,vectors,flags(records),detail,check)
    summary = summarize(calls)
    base = report["scores"]["combined"]["reviews"]["3"]["per_goat"]
    removed = visibility["methods"]["3"]["shape_covered"]
    for name,counts in summary["baseline"].items():
        expected = base[name]
        if (counts["correct"]!=expected["correct"]-removed["lost_by_name"][name] or
                counts["wrong"]!=expected["named"]-expected["correct"]-removed["avoided_by_name"][name]):
            raise ValueError("Visibility baseline changed")
    verify()
    result = dict(timestamp=datetime.now(UTC).isoformat(),version=report["version"],summary=summary,calls=calls,
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    save(folder/"marking-probe.json",result)
    for k,v in summary.items():
        print(k, sum(x["correct"] for x in v.values()),sum(x["wrong"] for x in v.values()),v["Nova"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as checkpoint:
        config=json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.folder,checkpoint)
