"""Display decisions from an archived training-only illumination comparison."""
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest,NAMES
from stripe_fit import RECIPE,CONFIG


def panels(rows,cases):
    if (len(rows)!=len(cases) or any(r["split"]!="train" for r in rows)
            or len({r["id"] for r in rows})!=len(rows)):
        raise ValueError("Expected distinct training queries")
    for r,c in zip(rows,cases):
        if (c["id"]!=r["id"] or c["actual"]!=r["label"] or
                set(c["calls"])!={"original","uniform","striped"} or
                any(v is not None and v not in NAMES for v in c["calls"].values())):
            raise ValueError("Mismatched training results")
    def counts(group,method):
        calls=[c["calls"][method] for c in group]
        correct=sum(c["actual"]==v for c,v in zip(group,calls) if v)
        return dict(correct=correct,wrong=sum(bool(v) for v in calls)-correct)
    result=[]
    for title,group in [("Tagged striped light",[c for c in cases if c["tag"] and c["tag"][2]=="S"]),
                        ("All training queries",cases)]+[(n,[c for c in cases if c["actual"]==n]) for n in NAMES]:
        selected=[c for c in group if len(set(c["calls"].values()))>1 or title=="Tagged striped light"]
        result.append(dict(title=title,total=len(group),items=selected,
                           metrics={m:counts(group,m) for m in ("original","uniform","striped")}))
    return result


def publish(path,source,tags):
    report,base,labels=checked(path),checked(source),checked(tags)
    def gallery(folder):
        return partition(*[json.loads((folder/n).read_text()) for n in ("manifest.json","similarity.json")])[0]
    rows=gallery(path.parent)
    previous=gallery(tags.parent)
    if (report["source"]!=digest(base) or base["selection"]!=digest(rows)
            or report["config"]!=CONFIG or report["recipe"]!=RECIPE or report["tags"]!=digest(labels)
            or labels["selection"]!=digest(previous) or labels["source"]!="assistant"
            or {r["id"] for r in previous if r["label"] in ("Cosmo","Rowan")}!=set(labels["views"])
            or any(labels["views"].get(c["id"])!=c["tag"] for c in report["cases"])):
        raise ValueError("Changed training source")
    groups=panels(rows,report["cases"])
    key="stripe-review-"+digest(report)[:18]
    record=dict(id=key,title="Do simulated shadows improve recognition?",status="Training replay",
                timestamp=report["timestamp"],revision=report["revision"],
                recipe="Compare original references, uniform dimming and simulated shadows at equal mean illumination.",
                input="Each query was held out with its entire training date. Only references were augmented. Striped-light tags are provisional and cover Cosmo and Rowan.",
                result="The first group shows all tagged striped examples. Other groups show changed calls. Counts cover every query in the selected group.",
                decision="No deployment. All photos below show original observations.",
                next="Compare wrong names and lost matches with the original model.",stripe_panels=groups)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,[(g["title"],g["total"],len(g["items"]),[(m["correct"],m["wrong"]) for m in g["metrics"].values()]) for g in groups])


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
