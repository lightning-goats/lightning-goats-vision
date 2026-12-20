"""Attach a checked visibility replay to the local photo guide."""
import argparse
from datetime import datetime, UTC
import json
from pathlib import Path

from dashboard import ROOT,Store
from fit_guard import diagnostic
from head_views import inputs
from pose_gate import CONFIG,summarize
from recognition import digest


def checked_scores(report,gate):
    predictions = gate["predictions"]
    scores = {}
    for p in predictions:
        if p["id"] in scores or set(p["scores"])!={"size","quality","gradient"}:
            raise ValueError("Missing or repeated scores")
        scores[p["id"]] = p
    if (len(scores)!=len(report["items"]) or gate["summary"]!=summarize(predictions)
            or gate["config"]!=CONFIG):
        raise ValueError("Changed visibility replay")
    for x in report["items"]:
        p = scores[x["id"]]
        if (p["actual"],p["clear"],p["call"])!=(x["name"],x["pose_days"] is not None,x["call"]):
            raise ValueError("Changed predictions")
    return [dict(x,scores=scores[x["id"]]["scores"]) for x in report["items"]]


def publish(folder,store,check):
    _,tags,vis,report = inputs(folder,store,check,archive=True)
    gate = json.loads((folder/"pose-gate.json").read_text())
    if gate.pop("checksum")!=digest(gate) or gate["source"]!=digest([tags,vis,report]):
        raise ValueError("Inconsistent pose reports")
    items = checked_scores(report,gate)
    key = "pose-review-"+digest(gate)[:18]
    record = dict(id=key,title="Which names did the visibility check remove?",
                  status="Private training replay",revision=gate["revision"],
                  timestamp=datetime.now(UTC).isoformat(),
                  recipe="pose_gate.py and pose_review.py with one training day held out at a time.",
                  input="Archived replay on 136 training images. Later reviews are excluded. Direction and posture tags are provisional.",
                  result="Select a visibility check to compare retained errors and lost correct names. Scores are not probabilities.",
                  decision="Keep these filters experimental.",next="Review retained errors under each check.",
                  training_views=report|dict(heads=True,items=items,threshold=CONFIG["threshold"]))
    check()
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    with diagnostic(args.guarded) as check:
        publish(args.folder,Store(ROOT/config["database"],config),check)
