"""Pair review strategies on the same subsequent training observations."""
from collections import Counter,defaultdict
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest
from review_yield import DATES,partition as split


def compare(rows,trials):
    methods=["prior","all"]+[m+str(k) for k in (10,20) for m in ("balanced","uncertain","diverse")]
    pairs=defaultdict(dict)
    for t in trials:
        day=t["day"]
        name=t["method"]
        if day not in DATES[1:-1] or t["test_day"]!=DATES[DATES.index(day)+1] or name in pairs[day]:
            raise ValueError("Unpaired dates")
        _,test=split(rows,day,t["test_day"])
        picks=t["picks"]
        available=[i for i,r in enumerate(rows) if r["day"]==day]
        if (test!=t["test"] or [rows[i]["label"] for i in test]!=t["actual"]
                or not set(picks)<=set(available) or len(test)!=len(t["calls"])
                or (name=="prior" and picks) or (name=="all" and picks!=available)
                or (name not in ("prior","all") and
                    (len(picks)!=int(name[-2:]) or len({rows[i]["session"] for i in picks})!=len(picks)))):
            raise ValueError("Unexpected test or review sample")
        pairs[day][name]=t
    if set(pairs)!=set(DATES[1:-1]) or any(set(v)!=set(methods) for v in pairs.values()):
        raise ValueError("Incomplete comparison")
    output=[]
    for day,group in sorted(pairs.items()):
        for name in methods:
            t=group[name]
            reference="prior" if name in ("prior","all") or name.startswith("balanced") else "balanced"+name[-2:]
            changes=[]
            counts=Counter()
            for i,before,after in zip(t["test"],group[reference]["calls"],t["calls"],strict=True):
                actual=rows[i]["label"]
                counts["correct" if actual==after else "wrong" if after else "silent"]+=1
                if before!=after:
                    changes.append(dict(id=rows[i]["id"],actual=actual,before=before,after=after))
            output.append(dict(day=day,test_day=t["test_day"],method=name,reference=reference,
                               choices=dict(Counter(rows[i]["label"] for i in t["picks"])),
                               correct=counts["correct"],wrong=counts["wrong"],silent=counts["silent"],
                               changes=changes))
    return output


def main(path,source):
    report,base=checked(path),checked(source)
    rows,_=partition(*[json.loads((path.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    if digest(base)!=report["source"] or digest(rows)!=base["selection"]:
        raise ValueError("Different training data")
    data=compare(rows,report["trials"])
    key="review-yield-"+digest(report)[:18]
    record=dict(id=key,title="Which photos were worth reviewing?",status="Training replay",
                timestamp=report["timestamp"],revision=report["revision"],
                recipe="Select from a historical queue with names hidden, fit with the saved reviews, then test on the next training date.",
                input="The first 50 candidates come from the balanced queue. Each limited sample uses separate snapshots.",
                result="Uncertain favors similar scores for rival names. Diverse seeks views far from prior examples. Prior adds no photos. All uses the entire reviewed day.",
                decision="Two historical comparisons only. Live review order is unchanged.",
                next="Inspect changed names against the balanced queue at the same budget. Balanced and All compare with Prior.",
                review_yield=data)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    main(*map(Path,sys.argv[1:]))
