"""Pair competing head windows with recognition outcomes on the same training crops."""
from pathlib import Path
import json

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest
from rank_identity import locations
from regions import iou
from tracking import area


def compare(rows,tags,loc,rank,prior,parts,errors):
    if (prior["ids"]!=[r["id"] for r in rows] or any(r["split"]!="train" for r in rows)
            or sorted(p["method"] for p in parts)!=["balanced","combined","rank"]
            or any(p["source"]!=digest([rank,prior]) for p in parts)):
        raise ValueError("Mismatched identity predictions")
    methods={"mined":{k:[s["auto"] for s in v["scores"]] for k,v in prior["trials"].items()}}
    methods.update({p["method"]:p["trials"] for p in parts})
    cases=[dict(id=r["id"],name=r["label"],day=r["day"],manual=tags["boxes"][r["id"]],
                failed=r["id"] in errors,choices={}) for r in rows]
    for method,trial in methods.items():
        positions=locations(tags,loc,rank,method)
        for case,p,s in zip(cases,trial["pooled"],trial["spatial"],strict=True):
            predicted=positions[case["id"]]
            box=predicted["box"]
            manual=case["manual"]
            value=iou(box,manual) if manual else 0.
            if abs(value-predicted["iou"])>1e-9:
                raise ValueError("Changed localization")
            case["choices"][method]=dict(box=box,iou=value,pooled=p,grid=s,
                scale=area(box)/area(manual) if manual else None)
    return sorted(cases,key=lambda c:(not c["failed"],c["day"],c["name"]))


def stats(cases):
    for method in ("mined","combined","balanced","rank"):
        marked=[c for c in cases if c["manual"]]
        def correct(c,k):
            return (c["choices"][method][k]>0)==(c["name"]=="Nova")
        def hit(c):
            return c["choices"][method]["iou"]>=.5
        print(method,sum(map(hit,marked)),sum(c["choices"][method]["scale"]>=2 for c in marked),
              sum(c["choices"][method]["scale"]<=.5 for c in marked))
        for k in ("pooled","grid"):
            print(k,sum(correct(c,k) for c in marked),sum(correct(c,k) and hit(c) for c in marked),
                  sum(correct(c,k) for c in cases if not c["manual"]),
                  [round(c["choices"][method][k],3) for c in cases if c["failed"]])


def publish(source,annotations,locator,rank_path,reference,prior_path,loss_path,*paths):
    base,tags,loc,rank,heads,prior,loss=map(checked,(source,annotations,locator,rank_path,reference,prior_path,loss_path))
    parts=list(map(checked,paths))
    gallery,_=partition(*[json.loads((source.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    if (tags["selection"]!=digest(gallery) or loc["source"]!=digest([tags,base]) or
            heads["locator"]!=digest(loc) or prior["source"]!=digest(heads) or loss["source"]!=digest(base)
            or len({p["revision"] for p in parts})!=1):
        raise ValueError("Different training sources")
    rows=[r for r in gallery if r["label"] in ("Cosmo","Nova")]
    failed={f["selected"] for f in loss["results"]["agreement"]["failures"] if f["shown"]=="Nova"}
    cases=compare(rows,tags,loc,rank,prior,parts,failed)
    stats(cases)
    key="rank-review-"+digest(cases)[:18]
    record=dict(id=key,title="Does a better head box improve recognition?",status="Training diagnostic",
                timestamp=max(p["timestamp"] for p in parts),revision=parts[0]["revision"],
                recipe="Change the query window only. Reproduce the paired models and all manual head scores first.",
                input="The first three cases are Cosmo crops that received Nova’s name after a simulated detection loss.",
                result="A head hit needs at least 50% overlap with the provisional gold outline. A joint hit also gets the two-goat identity right.",
                decision="Private comparison. Positive marking scores favor Nova.",
                next="Compare oversized windows, missed heads and apparent successes outside the head.",rank_cases=cases)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
