"""Training-only comparison of coat ridge losses by animal and day."""
from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import time

from coat_ridge import CONFIG, folds
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import digest, NAMES
from recurring_views import unchanged
from replay_inputs import cached_matrix
from reviewed_dataset import save, snapshot
from visibility_audit import flags


def summary(samples, guesses, method):
    result = {n:Counter() for n in (*NAMES,"other")}
    for row,guess in zip(samples,guesses,strict=True):
        actual = row["label"]
        name = guess[method][0] if guess[method] else None
        group = actual if actual in NAMES else "other"
        result[group]["support"] += 1
        if name:
            if actual==name:
                result[group]["correct"] += 1
            else:
                result[group]["wrong"] += 1
                result[name]["false"] += 1
    return result


def run(folder, check, omitted=None):
    start = time.monotonic()
    config = json.loads((ROOT/"config.json").read_text())
    store = Store(ROOT/config["database"],config)
    def load(key):
        return json.loads((folder/(key+".json")).read_text())
    manifest = load("manifest")
    gallery,_ = partition(manifest,load("similarity"))
    probe = load("coat-probe")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if (not unchanged(manifest,snapshot(store,days,"America/Denver"))
                or probe["version"]!=manifest["dataset_version"]):
            raise ValueError("Changed reviews")
    verify()
    checksum = probe["scores"]["combined"]["feature_sha256"]
    with (folder/"proposal-gallery.f64").open("rb") as stream:
        matrix = cached_matrix(stream.read(320*630*8+1),len(gallery),checksum)
    with store.connect() as db:
        records = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",
                   (s["id"],)).fetchone()[0]) for s in gallery]
    marks = flags(records)
    report = dict(config=CONFIG,version=manifest["dataset_version"],seed=None,
                  selection=digest(gallery),geometry=digest(records),feature_sha256=checksum,
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  timestamp=datetime.now(UTC).isoformat(),omitted=omitted,results={})
    for mode in ("none","goat","goat-day"):
        res = folds(gallery,matrix,marks,check,omitted,balance=mode)
        report["results"][mode]=res
        for method in ("ridge","daily"):
            totals = summary(gallery,res["predictions"],method)
            print(mode,method,*(sum(r[k] for r in totals.values()) for k in ("correct","wrong")),
                  {n:[v["correct"],v["wrong"],v["false"]] for n,v in totals.items()},flush=True)
    verify()
    report["elapsed_s"]=round(time.monotonic()-start,3)
    key = digest(report)
    save(folder/("balanced-coat-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--omit",choices=NAMES)
    args=parser.parse_args()
    with diagnostic(True) as check:
        run(args.folder,check,args.omit)
