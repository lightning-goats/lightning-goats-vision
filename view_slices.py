"""Stratify archived training decisions by box proportions and off-crop light."""
import argparse
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess

from dashboard import Store, ROOT
from marking_probe import summarize
from recognition import digest, split_membership
from reviewed_dataset import save
from shortcut_audit import surroundings


def classify(meta, light):
    x,y,r,b = meta["box"]
    if not (x<r and y<b):
        raise ValueError("Invalid target")
    shape = "narrow" if 4*(r-x)<=3*(b-y) else "other"
    tone = "missing" if light is None else "bright" if light>=150 else "dimmer"
    return shape, tone


def stratify(rows, metadata, lights, calls):
    labels = {s["id"]:s["label"] for s in rows}
    decisions = {c["id"]:c for c in calls}
    if len(decisions)!=len(calls) or any(labels.get(c["id"])!=c["actual"] for c in calls):
        raise ValueError("Unmatched training decisions")
    groups = defaultdict(list)
    for row, meta, light in zip(rows,metadata,lights,strict=True):
        if row["split"]!="train":
            raise ValueError("Training queries only")
        shape,tone = classify(meta,light)
        for key in ("all",shape,tone):
            groups[key].append(row["id"])
    results = {}
    for name,ids in groups.items():
        selected = [decisions[k] for k in ids if k in decisions]
        results[name] = dict(support=dict(Counter(labels[k] for k in ids)),
                             claims=summarize(selected)["baseline"],
                             two_days=summarize(selected)["two_days"])
    return results


def inspect(store, folder):
    manifest, audit, geometry, report = [json.loads((folder/name).read_text()) for name in
        ("manifest.json","similarity.json","visibility.json","marking-probe.json")]
    version = digest({k:v for k,v in manifest.items() if k!="dataset_version"})
    if (manifest["dataset_version"]!=version or audit["dataset_version"]!=version
            or audit["final"] is not False or audit["counts"]["cross_split"]
            or any(d["version"]!=version for d in (geometry,report))):
        raise ValueError("Expected matching training reports")
    rows = [s for s in split_membership(manifest)["train"] if s["id"] not in audit["repeated_training"]]
    if len(rows)>256:
        raise ValueError("Too many queries")
    with store.connect() as db:
        records = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",(s["id"],)).fetchone()[0])
                   for s in rows]
    if digest(records)!=geometry["provenance"]:
        raise ValueError("Geometry changed")
    lights, checksums = [], []
    for s,meta in zip(rows,records,strict=True):
        raw = store.crops.image(s["id"],context=True)
        checksums.append(sha256(raw).hexdigest() if raw else None)
        rgb = surroundings(raw,meta)
        lights.append(mean(rgb) if rgb is not None else None)
    groups = stratify(rows,records,lights,report["calls"])
    if (groups["all"]["claims"]!=report["summary"]["baseline"]
            or groups["all"]["two_days"]!=report["summary"]["two_days"]):
        raise ValueError("Archived counts changed")
    return dict(version=version,contexts=digest(checksums),groups=groups)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    data = inspect(Store(ROOT/config["database"],config),args.folder)
    data.update(timestamp=datetime.now(UTC).isoformat(),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    save(args.folder/"view-slices.json",data)
    for name,g in data["groups"].items():
        print(name,g["support"],[(sum(x["correct"] for x in g[k].values()),
                                  sum(x["wrong"] for x in g[k].values())) for k in ("claims","two_days")])
