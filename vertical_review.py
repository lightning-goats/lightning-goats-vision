"""Publish cross-day whole-body decisions for reviewed training photos."""
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest
from vertical_coat import groups,summarize,CONFIG


def join(rows,base,herd,report):
    parts=groups(rows,herd)
    results=report["results"]
    if (base["selection"]!=digest(rows) or report["source"]!=digest([base,herd])
            or report["config"]!=CONFIG or results["original"]!=base["results"]["none"]
            or set(results)!={"original","lower","middle","both"}):
        raise ValueError("Different training inputs")
    cases=[dict(id=r["id"],label=r["label"],day=r["day"],part=p,calls={})
           for r,p in zip(rows,parts,strict=True)]
    for key,trial in results.items():
        if summarize(rows,parts,trial["predictions"])!=report["summary"][key]:
            raise ValueError("Different scores")
        for case,p in zip(cases,trial["predictions"],strict=True):
            case["calls"][key]={k:p[k][0] if p[k] else None for k in ("ridge","agreement","daily")}
    return cases


def publish(source,heads,result):
    base,herd,report=map(checked,(source,heads,result))
    rows,_=partition(*[json.loads((source.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    cases=join(rows,base,herd,report)
    key="vertical-review-"+digest(cases)[:18]
    record=dict(id=key,title="Can coat transitions recover names on missed heads?",
                status="Training diagnostic",timestamp=report["timestamp"],revision=report["revision"],
                recipe="Compare brightness and color above each pixel in the middle and lower thirds of the inner crop.",
                input="Screened training views with each date excluded in turn. The two-goat equal-weight locator defines head groups.",
                result="Counts include withheld names. Agreement requires both ridge and retrieval to name the same goat.",
                decision="A bright patch may belong to the background. These features cannot confirm foot visibility.",
                next="Compare new errors and recovered names on the same reviewed images.",vertical_cases=cases)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
