"""Replay separate visual suggestions for one masked training date, without editing reviews."""
import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import time

from coat_probe import describe
from coat_ridge import CONFIG, predict
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import NAMES, digest, score_predictions
from recurring_views import unchanged
from replay_inputs import cached_matrix, read_crops
from reviewed_dataset import save, snapshot
from visibility_audit import flags


def arms(gallery, record, version):
    day = record["day"]
    votes = record["votes"]
    masked = [r for r in gallery if r["day"] == day]
    if (not masked or record["dataset"] != version or any(r["split"] != "train" for r in gallery)
            or set(votes) != {r["id"] for r in masked}
            or any(v is not None and v not in NAMES for v in votes.values())):
        raise ValueError("Expected one complete training day with explicit abstentions")
    base = [i for i,r in enumerate(gallery) if r["day"] != day]
    if not set(NAMES).issubset(gallery[i]["label"] for i in base):
        raise ValueError("Incomplete baseline")
    selected = [i for i,r in enumerate(gallery) if r["day"] != day or votes[r["id"]]]
    def subset(indices, assisted=False):
        rows = [dict(gallery[i]) for i in indices]
        if assisted:
            for row in rows:
                if row["day"] == day:
                    row["label"] = votes[row["id"]]
        return rows, indices
    return dict(base=subset(base), assisted=subset(selected, True),
                matched=subset(selected), full=subset(list(range(len(gallery)))))


def score(rows, names):
    return score_predictions((row, name or "Abstain", True)
                             for row,name in zip(rows,names,strict=True))


def totals(metrics):
    per = metrics["per_goat"].values()
    correct = sum(m["correct"] for m in per)
    claims = sum(m["named"] for m in per)
    return dict(correct=correct, wrong=claims-correct,
                withheld=sum(m["support"] for m in per)+metrics["unknown_support"]-claims)


def run(store, folder, expected, check):
    import numpy as np
    start = time.monotonic()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest, prior, record = map(load, ("manifest","coat-probe","blind-votes-"+expected[:16]))
    version = manifest["dataset_version"]
    if digest(record) != expected or prior["version"] != version:
        raise ValueError("Changed votes or gallery")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest, snapshot(store,days,"America/Denver")):
            raise ValueError("Changed reviews")
    verify()
    gallery, queries = partition(manifest, load("similarity"))
    variants = arms(gallery,record,version)
    train = cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),
                          prior["scores"]["combined"]["feature_sha256"])
    vectors = np.stack([describe(raw)["combined"] for _,raw in read_crops(store,queries,check)])
    with store.connect() as db:
        marks = flags([json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",
                                             (s["id"],)).fetchone()[0]) for s in queries])
    results = {}
    for name,(rows,indices) in variants.items():
        check()
        model, predictions = predict(rows,train[indices],vectors,marks)
        results[name] = dict(model=model,selection=digest(rows),count=len(rows),
                             scores={rule:score(queries,[p[rule][0] if p[rule] else None for p in predictions])
                                     for rule in ("ridge","daily")})
    masked = [r for r in gallery if r["day"] == record["day"]]
    visual = score(masked,[record["votes"][r["id"]] for r in masked])
    verify()
    report = dict(dataset=version, votes=expected, visual=visual, results=results,
                  queries=digest(queries), config=CONFIG, day=record["day"],
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  timestamp=datetime.now(UTC).isoformat(), elapsed_s=time.monotonic()-start)
    save(folder/("assisted-"+digest(report)[:16]+".json"),report)
    print(report["elapsed_s"], totals(visual))
    for name,r in results.items():
        print(name,r["count"],{k:totals(m) for k,m in r["scores"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("checksum")
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    with diagnostic(True) as check:
        run(Store(ROOT/config["database"],config),args.folder,args.checksum,check)
