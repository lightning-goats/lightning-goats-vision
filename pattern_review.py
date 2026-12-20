"""Compare markings on frozen training crops and separate validation Nova calls."""
from pathlib import Path
import json

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from facial_pattern import CONFIG
from paired_head_review import compare
from proposal_identity import receipts
from recognition import digest
from regions import iou


def validation_cases(prior,location,score):
    if (not prior["validation"] or location["source"]!=score["source"]
            or digest(location)!=score["locator"] or score["config"]!=CONFIG):
        raise ValueError("Mismatched validation stages")
    claims={c["id"]:c["actual"] for c in prior["cases"] if c["name"]=="Nova"}
    if (set(claims)!={p["id"] for p in location["predictions"]} or
            any(set(t["scores"])!=set(claims) for t in score["trials"].values())):
        raise ValueError("Different validation claims")
    cases=[dict(id=p["id"],name=claims[p["id"]],auto=p["box"],
                scores={k:v["scores"][p["id"]] for k,v in score["trials"].items()})
           for p in location["predictions"]]
    return sorted(cases,key=lambda c:(c["name"]=="Nova",c["scores"]["spatial"]))


def add_audit(cases,audit):
    if (audit["source"]!=digest(cases) or audit["role"]!="post-hoc validation only"
            or audit["reviewer"]!="assistant"):
        raise ValueError("Different post-hoc evidence")
    result=[]
    for case,item in zip(cases,audit["items"],strict=True):
        if (case["id"]!=item["id"] or case["auto"]!=item["auto"]
                or iou(item["manual"],item["auto"])!=item["iou"]):
            raise ValueError("Mismatched head review")
        result.append(case|dict(manual=item["manual"],iou=item["iou"]))
    return result


def publish(source,annotations,locator,head_path,control,absence,pattern,baseline,location,score,audit_path=None):
    base,tags,loc,heads,whole,loss,training,prior,vl,vs=map(checked,(
        source,annotations,locator,head_path,control,absence,pattern,baseline,location,score))
    gallery,queries=partition(*[json.loads((source.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    refs=[r for r in gallery if r["label"] in ("Cosmo","Nova")]
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    rows,_=receipts(store,queries)
    if (not digest(gallery)==base["selection"]==tags["selection"] or not loss["source"]==prior["source"]==digest(base)
            or not loc["source"]==heads["source"]==whole["source"]==digest([tags,base])
            or heads["locator"]!=digest(loc) or training["source"]!=digest(heads)
            or training["ids"]!=heads["ids"] or training["config"]!=CONFIG
            or vl["source"]!=digest([tags,prior,rows,refs])):
        raise ValueError("Changed source")
    errors={f["selected"] for f in loss["results"]["agreement"]["failures"] if f["shown"]=="Nova"}
    cases=compare(refs,tags["boxes"],loc,heads,whole,errors)
    lookup={c["id"]:c for c in cases}
    for method,t in training["trials"].items():
        for k,s in zip(training["ids"],t["scores"],strict=True):
            for field,v in s.items():
                lookup[k]["scores"][method+"_"+field]=v
    validation=validation_cases(prior,vl,vs)
    sources=[training,vs,whole,loss]
    if audit_path:
        audit=checked(audit_path)
        validation=add_audit(validation,audit)
        sources.append(audit)
    key="markings-"+digest(sources)[:18]
    record=dict(id=key,title="Can light markings distinguish Cosmo from Nova?",
                status="Private diagnostic",timestamp=vs["timestamp"],revision=vs["revision"],
                recipe="Train on simultaneous pairs. Compare the amount of local contrast with its placement in a grid.",
                input="Training uses other dates. Validation reuses the ten Nova calls remaining after overlap and duplicate checks on December 17.",
                result="Positive values favor Nova. On validation the pooled rule kept every call. The grid withheld Rowan and one correctly named Nova.",
                decision="Do not promote. This validation sample contains one false Nova call.",
                next="Compare the two withheld photos, then inspect the three training removal errors.",
                pattern_cases=dict(training=cases,validation=validation))
    if audit_path:
        record["title"]="Where did the model look on validation photos?"
        record["input"]+=" Solid validation outlines were estimated by the assistant after scoring. Only dashed automated boxes were used for these decisions."
        record["result"]+=f' The automatic region reached half overlap on {sum(c["iou"]>=.5 for c in validation)} of {len(validation)} reviewed calls.'
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,len(cases),len(validation))


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
