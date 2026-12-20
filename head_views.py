"""Compare cross-day reference coverage against frozen whole and head predictions."""
import argparse
from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess

from coat_validation import partition
from dashboard import ROOT, Store
from ear_color import CONFIG, combine_visibility
from fit_guard import diagnostic
from recognition import digest
from recurring_views import unchanged
from reviewed_dataset import snapshot
from training_views import summarize


def archived_subset(frozen,current):
    """Only for displaying finished reports. All original reviews must survive exactly."""
    ids = {r["id"] for r in frozen["samples"]}
    if any(r["id"] not in ids and r["split"] not in ("train","holdout") for r in current["samples"]):
        return False
    subset = current | dict(samples=[r for r in current["samples"] if r["id"] in ids])
    return unchanged(frozen,subset)


def inputs(folder,store,check,*,archive=False):
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    def checked(name):
        d = load(name)
        if d.pop("checksum")!=digest(d):
            raise ValueError("Changed "+name)
        return d
    check()
    manifest = load("manifest")
    rows,_ = partition(manifest,load("similarity"))
    tags,parent,scan = [checked(n) for n in ("head-views","view-tags","recurring-scan")]
    ann,old,vis = [checked("ear-"+n) for n in ("boxes","automatic","visibility")]
    if (tags["parent"]!=digest(parent) or tags["source"]!="assistant"
            or any(tags["views"].get(k)!=v for k,v in parent["views"].items())
            or any(source["selection"]!=digest(rows) for source in (tags,ann,scan["metadata"]))
            or vis["source"]!=digest([parent,ann,manifest["dataset_version"]])
            or vis["baseline"]!=digest(old) or vis["config"]!=CONFIG):
        raise ValueError("Inconsistent view inputs")
    boxes = ann["boxes"]
    cohort = [r for r in rows if r["id"] in boxes]
    decisions = combine_visibility(cohort,boxes,old["five"]["decisions"],vis["unclear"]["decisions"])
    calls = {d["id"]:d["results"]["fused"] for d in decisions}
    guesses = [calls[r["id"]]["name"] if r["id"] in calls and calls[r["id"]]["margin"]>CONFIG["margin"]
               else None for r in rows]
    report = summarize(rows,tags["views"],guesses,scan["pairs"],heads=boxes)
    days = json.loads((store.path.parent/"recording-days.json").read_text())
    check()
    valid = archived_subset if archive else unchanged
    if not valid(manifest,snapshot(store,days,"America/Denver")):
        raise ValueError("Reviews changed")
    return cohort,tags,vis,report


def publish(folder,store,check):
    cohort,tags,vis,report = inputs(folder,store,check)
    matched = [x for x in report["items"] if x["pose_days"]]
    unclear = sum(x["pose_days"] is None for x in report["items"])
    wrong = [x for x in matched if x["call"] and x["call"]!=x["name"]]
    key = "head-views-"+digest([tags,vis,report])[:18]
    record = dict(id=key,title="Head references across training days",status="Training diagnostic",
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip(),
                  timestamp=datetime.now(UTC).isoformat(),recipe="head_views.py with local head-views and ear-visibility",
                  input="Reviewed identities with provisional pose and visibility tags. Predictions use the whole crop and automatically located head.",
                  result=f"{len(matched)} of {len(cohort)} queries have a marked reference in the same pose on another day. {unclear} poses were unclear. {len(wrong)} errors occurred despite a matching pose.",
                  decision="Use the guide to find missing views. A shared pose does not guarantee a correct match.",
                  next="Include similar photos for a complete count. Check unknown head directions separately.",
                  training_views=report|dict(heads=True))
    check()
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,record["result"])
    for name in report["stats"]:
        items = [x for x in report["items"] if x["name"]==name]
        print(name,Counter((bool(x["pose_days"]),x["call"]) for x in items),
              Counter(x["tag"][:2] for x in items if not x["pose_days"]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    with diagnostic(args.guarded) as check:
        publish(args.folder,Store(ROOT/config["database"],config),check)
