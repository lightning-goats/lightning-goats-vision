"""Publish matched-source head and whole-crop comparisons for reviewed training pairs."""
from collections import Counter
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from paired_coat import pairs
from recognition import digest


def compare(rows,boxes,loc,heads,whole,failures):
    matched=[(a,b) for a,b in pairs(rows) if boxes[rows[a]["id"]] and boxes[rows[b]["id"]]]
    if (heads["ids"]!=[r["id"] for r in rows] or heads["ids"]!=whole["ids"]
            or heads["pairs"]!=whole["pairs"] or [list(p) for p in matched]!=heads["pairs"]):
        raise ValueError("Different training comparisons")
    predictions={p["id"]:p for p in loc["location"]["predictions"] if p["method"]=="mined"}
    cases=[]
    for r,h,w in zip(rows,heads["scores"],whole["scores"],strict=True):
        key=r["id"]
        manual=boxes[key]
        p=predictions[key]
        if bool(manual)!=(h["manual"] is not None) or p["day"]!=r["day"]:
            raise ValueError("Visibility mismatch")
        cases.append(dict(id=key,name=r["label"],day=r["day"],manual=manual,auto=p["box"],
                          iou=p["iou"],failed=key in failures,
                          scores=dict(whole=w["auto"],manual=h["manual"],auto=h["auto"])))
    cases.sort(key=lambda c:(not c["failed"],c["day"],c["name"]))
    return cases


def summarize(cases):
    for field in ("whole","manual","auto"):
        for visible in (True,False):
            selected=[c for c in cases if bool(c["manual"])==visible and c["scores"][field] is not None]
            if selected:
                print(field,visible,Counter((c["name"],c["scores"][field]>0) for c in selected))


def publish(source,annotations,location,score,control,absence):
    base,tags,loc,heads,whole,loss=map(checked,(source,annotations,location,score,control,absence))
    g,_=partition(*[json.loads((source.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    if (digest(g)!=tags["selection"] or digest(g)!=base["selection"] or loss["source"]!=digest(base)
            or heads["locator"]!=digest(loc) or not heads["source"]==whole["source"]==loc["source"]==digest([tags,base])
            or (loc["stage"],heads["stage"],whole["stage"])!=("locate","score","whole")):
        raise ValueError("Mismatched cohort")
    rows=[r for r in g if r["label"] in ("Cosmo","Nova")]
    failed={f["selected"] for f in loss["results"]["agreement"]["failures"] if f["shown"]=="Nova"}
    cases=compare(rows,tags["boxes"],loc,heads,whole,failed)
    summarize(cases)
    for c in cases:
        if c["failed"]:
            print(c["day"],round(c["iou"],3),c["scores"])
    key="paired-head-"+digest([heads,whole,loss])[:18]
    record=dict(id=key,title="Does a closer look at the head help distinguish Cosmo and Nova?",
                status="Training diagnostic",timestamp=max(heads["timestamp"],whole["timestamp"]),
                revision=heads["revision"],recipe="Fit on the same marked pairs, with each query date excluded. Compare whole crop, manual head and automatic head.",
                input="Provisional head boxes on training crops. Positive scores favor Nova. The manual head is a diagnostic reference only.",
                result="The first cases are Cosmo crops called Nova when Nova’s detection was removed. The scores are independent of the other goat at test time.",
                decision="This two-goat comparison cannot authorize live names.",
                next="Review head placement and failures, including views without a clear head.",head_pairs=cases)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
