"""Publish paired comparisons for the training-only ear and face diagnostic."""
import argparse
from datetime import UTC,datetime
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT, Store
from recognition import digest
from recurring_views import unchanged
from reviewed_dataset import snapshot


def select_examples(manual,automatic,location,boxes,rows):
    index = {r["id"]:r for r in rows if r["split"]=="train"}
    predicted = {p["id"]:p for p in location if p["method"]=="mined"}
    changes = []
    for a,b in zip(manual,automatic,strict=True):
        key = a["id"]
        if key!=b["id"] or a["actual"]!=b["actual"] or a["actual"]!=index[key]["label"]:
            raise ValueError("Unpaired query")
        left,right = [r["results"]["head"] for r in (a,b)]
        if left["name"]!=a["actual"] or right["name"]==a["actual"]:
            continue
        ref = index[right["reference"]]
        if ref["label"]!=right["name"] or ref["day"]==index[key]["day"]:
            raise ValueError("Invalid match")
        changes.append(dict(id=key,actual=a["actual"],shown=right["name"],reference=ref["id"],
                            manual=boxes[key],automatic=predicted[key]["box"],iou=predicted[key]["iou"]))
    return sorted(changes,key=lambda x:(x["iou"],x["id"]))


def publish(folder,store):
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    def checked(name):
        r = load(name)
        if r.pop("checksum")!=digest(r):
            raise ValueError("Changed report")
        return r
    manifest = load("manifest")
    rows,_ = partition(manifest,load("similarity"))
    manual,auto,loc,boxes = [checked("ear-"+k) for k in ("manual","automatic","locate","boxes")]
    source = digest([checked("view-tags"),boxes,manifest["dataset_version"]])
    days = json.loads((store.path.parent/"recording-days.json").read_text())
    if (not unchanged(manifest,snapshot(store,days,"America/Denver")) or boxes["selection"]!=digest(rows)
            or any(r["source"]!=source for r in (manual,auto,loc)) or auto["locator"]!=digest(loc)
            or manual["references"]!=auto["references"] or manual["config"]!=auto["config"]):
        raise ValueError("Unmatched training reports")
    examples = select_examples(manual["five"]["decisions"],auto["five"]["decisions"],
                               loc["location"]["predictions"],boxes["boxes"],rows)
    table = []
    for method in ("whole","head","color","head_color","fused","fused_color"):
        table.append([method]+[f"{r[k]['summary'][method]['correct']} / {r[k]['total']}"
                              for r in (manual,auto) for k in ("pair","five")])
    key = "ear-regions-"+digest([manual,auto])[:18]
    record = dict(id=key,title="Does head color help identify goats?",status="Training diagnostic",
                  revision=auto["revision"],timestamp=datetime.now(UTC).isoformat(),
                  recipe="ear_color.py with manual, locate and automatic stages",
                  input="Training views with a visible head. Reference photos always use manual boxes from other days.",
                  result=f"Automatic head selection changed {len(examples)} correct head matches to wrong ones.",
                  decision="Keep this comparison private. All rows force a choice among the available goats.",
                  next="Review examples where the automatic region missed identifying details.",
                  ear_results=table,ear_cases=examples)
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,len(examples),table)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    publish(args.folder,Store(ROOT/config["database"],config))
