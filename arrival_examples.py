"""Publish reviewed training examples for the simulated arrival tie experiment."""
import argparse
from datetime import UTC, datetime
import json
from pathlib import Path

from arrival_appearance import encounters
from coat_validation import partition
from dashboard import ROOT, Store
from recognition import NAMES, digest
from recurring_views import unchanged
from reviewed_dataset import snapshot


def examples(rows,details):
    failures = {}
    for (a,b,c,seconds),r in zip(encounters(rows),details,strict=True):
        if ([a["id"],b["id"],c["id"]]!=r["ids"] or b["label"]!=r["target"]
                or c["label"]!=r["peer"] or seconds!=r["seconds"]):
            raise ValueError("Mismatched receipt or labels")
        if r["appearance"]!=["wrong","wrong"]:
            continue
        # Prioritize the requested Dexter/Rowan distinction, then shortest interval.
        rank = ({b["label"],c["label"]}!={"Dexter","Rowan"},seconds,b["id"],c["id"])
        if b["label"] not in failures or rank<failures[b["label"]][0]:
            failures[b["label"]] = rank,[dict(id=x["id"],label=x["label"],captured=x["captured_utc"])
                                          for x in (a,b,c)]
    return [failures[name][1] for name in NAMES if name in failures]


def publish(store,folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    rows,_ = partition(manifest,json.loads((folder/"similarity.json").read_text()))
    report = json.loads((folder/"arrival-appearance.json").read_text())
    checksum = report.pop("checksum")
    days = json.loads((store.path.parent/"recording-days.json").read_text())
    if (digest(report)!=checksum or report["selection"]!=digest(rows)
            or report["version"]!=manifest["dataset_version"]
            or not unchanged(manifest,snapshot(store,days,"America/Denver"))):
        raise ValueError("Changed appearance inputs")
    cases = examples(rows,report["details"])
    key = "arrival-appearance-"+checksum[:18]
    total = len(report["details"])
    correct = sum(row["appearance"]==["correct","correct"] for row in report["details"])
    record = dict(id=key,title="Competing arrivals · appearance errors",timestamp=datetime.now(UTC).isoformat(),
                  revision=report["revision"],recipe="arrival_appearance.py followed by arrival_examples.py",
                  status="Training diagnostic",input="Synthetic equal distances, real training images. Each goat can appear in several pairs.",
                  result=f"Correct in both detection orders for {correct} of {total} comparisons. One error shown per affected goat.",
                  decision="Keep arrival holds. Color alone cannot reliably resolve ties.",
                  next="Inspect ambiguous pairs for pose and lighting differences.",arrival_cases=cases)
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,len(cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    publish(Store(ROOT/config["database"],config),args.folder)
