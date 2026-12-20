"""Pair projected decisions with the original, including unseen identity trials."""
from collections import Counter
import json
from pathlib import Path

from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from recognition import digest,NAMES
from recurring_views import select


def join(rows,notes,base,missing,known,unknown):
    eligible={day:{rows[i]["id"]:rows[i]["label"] for i in select(rows,day,None,"baseline")[0]}
              for day in {r["day"] for r in rows}}
    previous={(n,q["id"]):q["prediction"] for n,t in missing["result"].items() for q in t["queries"]}
    cases=[]
    for r,a,b,u in zip(rows,base["results"]["middle"]["predictions"],known["predictions"],
                       unknown["predictions"],strict=True):
        label=r["label"]
        result=dict(id=r["id"],day=r["day"],label=label,tag=notes["lighting"].get(r["id"]))
        def call(p,omitted=None):
            value=p["agreement"]
            if not value:
                return None
            name,key,_=value
            if name not in NAMES or name==omitted or eligible[r["day"]].get(key)!=name:
                raise ValueError("Ineligible reference")
            return dict(name=name,id=key)
        result["known"]=[call(a),call(b)]
        if label in NAMES:
            result["unknown"]=[call(previous[label,r["id"]],label),call(u,label)]
        elif u is not None:
            raise ValueError("Unrecognized omission target")
        cases.append(result)
    return cases


def totals(cases,scope):
    counts=Counter()
    for c in cases:
        if scope not in c:
            continue
        a,b=[v["name"] if v else None for v in c[scope]]
        counts["n"]+=1
        for key,name in (("original",a),("projected",b),("both",a if a==b else None)):
            if name:
                counts[key+("_right" if name==c["label"] else "_wrong")]+=1
        if b and a!=b:
            counts["new_right" if b==c["label"] else "new_wrong"]+=1
    return counts


def publish(cache,tags,archive,prior,full,omit):
    data,notes,base,missing,known,unknown=map(checked,(cache,tags,archive,prior,full,omit))
    rows,_=partition(*[json.loads((archive.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    if (notes["selection"]!=digest(rows) or missing["source"]!=digest(data) or missing["arm"]!="middle"
            or known["mode"]!="known" or unknown["mode"]!="unknown" or known["revision"]!=unknown["revision"]
            or not known["source"]==unknown["source"]==digest([base,notes])):
        raise ValueError("Changed trials")
    cases=join(rows,notes,base,missing,known,unknown)
    for scope in ("known","unknown"):
        print(scope,totals(cases,scope))
    key="projection-review-"+digest(cases)[:18]
    record=dict(id=key,title="Does removing lighting cues help reject unfamiliar goats?",
                status="Training diagnostic",timestamp=unknown["timestamp"],revision=known["revision"],
                recipe="Compare the original coat model and a model that removes three lighting directions learned from other dates.",
                input="Agreement calls only. The omission trial removes each query goat from both lighting estimation and identity fitting.",
                result="Each photo links to its reviewed crop. When the identity is omitted, every assigned name is wrong.",
                decision="Both models remain offline. Lighting notes are provisional.",
                next="Inspect new errors and shared mistakes before using the projected scores.",projection_cases=cases)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(*map(Path,sys.argv[1:]))
