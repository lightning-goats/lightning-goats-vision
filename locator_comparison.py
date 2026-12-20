"""Publish a paired training-only head localization audit."""
import argparse
from collections import Counter
from datetime import datetime, UTC
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from recognition import digest
from regions import iou
from recurring_views import unchanged
from reviewed_dataset import snapshot


def rank_counts(predictions,n):
    kept = sorted(predictions,key=lambda p:(-p["score"],p["id"]))[:n]
    return Counter("unclear" if not p["visible"] else "hit" if p["iou"]>=.5 else "miss" for p in kept)


def agreement(linear,kernel,*,threshold=None):
    index = {p["id"]:p for p in kernel}
    pairs = []
    for p in linear:
        q = index[p["id"]]
        if p["visible"]!=q["visible"]:
            raise ValueError("Inconsistent visibility")
        if threshold is not None and min(p["score"],q["score"])<threshold:
            continue
        if iou(p["box"],q["box"])>=.5:
            pairs.append((p,q))
    return [dict(total=len(pairs),hits=sum(t[i]["iou"]>=.5 for t in pairs),
                 unclear=sum(not t[i]["visible"] for t in pairs)) for i in (0,1)]


def changes(rows,boxes,linear,kernel):
    index = {r["id"]:r for r in rows if r["split"]=="train"}
    before = {p["id"]:p for p in linear}
    after = {p["id"]:p for p in kernel}
    if (len(before)!=len(linear) or len(after)!=len(kernel) or set(boxes)!=set(before)
            or set(boxes)!=set(after) or not set(boxes)<=set(index)):
        raise ValueError("Inconsistent training examples")
    cases = []
    for k,manual in boxes.items():
        a,b = before[k],after[k]
        if (a["iou"]>=.5)==(b["iou"]>=.5) or not manual:
            continue
        cases.append(dict(id=k,name=index[k]["label"],manual=manual,linear=a["box"],kernel=b["box"],
                          old=a["iou"],new=b["iou"]))
    return sorted(cases,key=lambda c:(c["new"]<.5,-abs(c["new"]-c["old"]),c["id"]))


def publish(store,folder):
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    def checked(name):
        r = load(name)
        if r.pop("checksum")!=digest(r):
            raise ValueError("Changed "+name)
        return r
    manifest = load("manifest")
    gallery,_ = partition(manifest,load("similarity"))
    annotations,loc,old,result,new = [checked(n) for n in
        ("ear-boxes","ear-locate","ear-automatic","head-kernel","ear-kernel")]
    days = json.loads((store.path.parent/"recording-days.json").read_text())
    if (not unchanged(manifest,snapshot(store,days,"America/Denver"))
            or annotations["selection"]!=digest(gallery) or result["source"]!=digest(loc)
            or new["baseline"]!=digest(old) or new["candidate"]!=digest(result)
            or loc["location"]["selection"]!=digest(annotations["boxes"])):
        raise ValueError("Unmatched experiment inputs")
    a = [p for p in loc["location"]["predictions"] if p["method"]=="mined"]
    b = result["predictions"]
    cases = changes(gallery,annotations["boxes"],a,b)
    rows = []
    for name,field in (("All marked","all"),("Small","small"),("Medium","medium"),("Large","large"),
                       ("Upright","1:U"),("Resting","1:R"),("Striped light","2:S"),("Mesh or posts","2:M")):
        left,right = [result[side].get(field,{}) for side in ("before","after")]
        total = left.get("hit",0)+left.get("miss",0)
        rows.append([name,total,left.get("hit",0),right.get("hit",0)])
    for count in (20,26,40,52):
        rows.append(["Top "+str(count),count,rank_counts(a,count)["hit"],rank_counts(b,count)["hit"]])
    for title,threshold in (("Agree",None),("Agree ≥ 0.8",.8)):
        left,right = agreement(a,b,threshold=threshold)
        print(title,left,right)
        rows.append([title,left["total"],left["hits"],right["hits"]])
    print(rows)
    key = "head-kernel-"+digest(new)[:18]
    record = dict(id=key,title="Head location · linear and nonlinear comparison",status="Training diagnostic",
                  timestamp=datetime.now(UTC).isoformat(),revision=new["revision"],
                  recipe="head_kernel.py followed by ear_color.py kernel and locator_comparison.py",
                  input="Same training photos, same grid, other days only. Each hit overlaps the manual head box by at least 50% IoU.",
                  result="Whole crop plus head gave %d versus %d correct first choices on 85 marked heads."%
                         tuple(r["five"]["summary"]["fused"]["correct"] for r in (old,new)),
                  decision="Keep private. Localization hits do not guarantee correct names.",
                  next="Inspect both gains and losses on the same photos.",
                  location_table=rows,location_changes=cases)
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,Counter(c["new"]>=.5 for c in cases))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    publish(Store(ROOT/config["database"],config),args.folder)
