"""Replay a 3:1 crop rejection rule against archived training-day mistakes."""
from collections import Counter
import argparse
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack

from dashboard import ROOT, Store
from recognition import NAMES, digest, split_membership
from reviewed_dataset import save


def extreme(png):
    if len(png)<24 or png[:16]!=b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR":
        raise ValueError("Expected PNG dimensions")
    width,height = unpack(">II",png[16:24])
    if not min(width,height):
        raise ValueError("Invalid dimensions")
    return max(width,height)>3*min(width,height)


def inspect(store,manifest,audit,report):
    version=digest({k:v for k,v in manifest.items() if k!="dataset_version"})
    if (version!=manifest["dataset_version"] or version!=report["version"] or
            version!=audit["dataset_version"] or audit["final"] is not False or
            audit["counts"]["cross_split"]):
        raise ValueError("Reports differ")
    rows=[s for s in split_membership(manifest)["train"] if s["id"] not in audit["repeated_training"]]
    evaluation=digest(sorted((s["id"],s["label"],s["day"]) for s in rows))
    reviews=report["scores"]["combined"]["reviews"]
    if any(v["evaluation_set"]!=evaluation for v in reviews.values()):
        raise ValueError("Mismatched query set")
    blocked={}
    for row in rows:
        raw=store.crops.image(row["id"])
        if not raw or sha256(raw).hexdigest()!=row["id"]:
            raise ValueError("Crop changed")
        if extreme(raw):
            blocked[row["id"]]=row["label"]
    result=dict(version=version,queries=len(rows),excluded=dict(Counter(blocked.values())),
                named_excluded=sum(label in NAMES for label in blocked.values()),avoided={})
    for method,v in reviews.items():
        wrong=sum(m["named"]-m["correct"] for m in v["per_goat"].values())
        cases=[f for f in v["failures"] if f["shown"]!="Abstain"]
        if len(cases)!=wrong:
            raise ValueError("Incomplete wrong-name list")
        result["avoided"][method]=sum(f["crop_id"] in blocked for f in cases)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    result=inspect(store,*(json.loads((args.folder/name).read_text()) for name in
                           ("manifest.json","similarity.json","coat-probe.json")))
    save(args.folder/"crop-shape.json",result)
    print(result)
