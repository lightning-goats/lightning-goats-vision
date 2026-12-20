"""Publish per-goat coverage and persistent misses from an archived training curve."""
from collections import defaultdict
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT, Store
from day_curve import splits, summarize
from exposure_review import checked
from recognition import NAMES, digest


def panels(rows, trials):
    calls=defaultdict(list)
    for (day,test,dates,_,repeats),t in zip(splits(rows),trials,strict=True):
        if (day!=t["day"] or dates!=tuple(t["dates"]) or repeats!=t["repeats"]
                or [rows[i]["id"] for i in test]!=t["ids"]
                or [rows[i]["label"] for i in test]!=t["actual"]):
            raise ValueError("Mismatched training folds")
        for i,name in zip(test,t["calls"],strict=True):
            calls[i].append(name)
    metrics=summarize(trials)
    result=[]
    for n in NAMES:
        cases=[]
        for i,votes in calls.items():
            if rows[i]["label"]==n and n not in votes:
                wrong=[v for v in votes if v]
                cases.append(dict(id=rows[i]["id"],errors=len(wrong),names=sorted(set(wrong))))
        counts=[m["goats"][n] for _,m in sorted(metrics.items())]
        result.append(dict(name=n,counts=counts,total=counts[-1]["support"],
                           cases=sorted(cases,key=lambda x:-x["errors"])))
    return sorted(result,key=lambda p:-len(p["cases"])/p["total"])


def main(path,source):
    report,base=checked(path),checked(source)
    gallery,_=partition(*[json.loads((path.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    if (digest(base)!=report["source"] or digest(gallery)!=base["selection"]
            or digest(summarize(report["trials"]))!=digest(report["summary"])):
        raise ValueError("Inconsistent training reports")
    data=panels(gallery,report["trials"])
    key="curve-"+digest(report)[:18]
    record=dict(id=key,title="Which goats benefit from more training days?",
                timestamp=report["timestamp"],revision=report["revision"],status="Training diagnostic",
                recipe="Fit every nonempty subset of other complete training days.",
                input="Each photo is tested once per combination. Counts include repeated tests.",
                result="Coverage is the share of reviewed goat photos correctly named. Select a goat to inspect photos missed in every combination.",
                decision="The photos below are distinct reviewed crops. A wrong name may recur in several trials.",
                next="Compare repeated confusions with consistently unnamed views.",day_curve=data)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key,[(x["name"],len(x["cases"])) for x in data])


if __name__=="__main__":
    import sys
    main(*map(Path,sys.argv[1:]))
