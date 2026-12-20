"""Audit shared lighting on screened cross-day matches. No tag is a model input."""
from collections import Counter
from datetime import UTC,datetime
from hashlib import sha256
from pathlib import Path
import subprocess
import time

from day_curve import training_inputs
from exposure_review import checked
from fit_guard import diagnostic
from recognition import digest,NAMES
from recurring_views import select
from reviewed_dataset import save
from vertical_coat import blend,CONFIG


def compare(train,scores,query,lighting,prior):
    if any(r["split"]!="train" for r in [query,*train]):
        raise ValueError("Expected training only")
    ranked=sorted(((r,float(v)) for r,v in zip(train,scores,strict=True)
                   if r["label"] in NAMES),key=lambda t:-t[1])
    tag=lighting[query["id"]]
    def item(pair):
        r,s=pair
        return dict(id=r["id"],day=r["day"],label=r["label"],tag=lighting[r["id"]],score=s)
    case=dict(id=query["id"],label=query["label"],day=query["day"],tag=tag)
    for group in ("own","rival"):
        subset=[p for p in ranked if (p[0]["label"]==query["label"])==(group=="own")]
        best=item(subset[0])
        ref=prior[group]
        if ref["id"]!=best["id"] or abs(best["score"]-ref["similarity"])>1e-9:
            raise ValueError("Archived match changed")
        pool=[r for r,v in subset if r["label"]==best["label"] and r["day"]==best["day"]]
        same=sum(lighting[r["id"]]==tag for r in pool)
        other=next((item(p) for p in subset if lighting[p[0]["id"]]!=tag),None)
        case[group]=best|dict(pool=len(pool),same=same,alternative=other)
    case["complete"]=set(NAMES)<={r["label"] for r,v in ranked if lighting[r["id"]]!=tag}
    case["ridge"]=prior["pred"]["ridge"][0] if prior["pred"]["ridge"] else None
    return case


def summarize(cases):
    result={}
    for c in cases:
        count=result.setdefault(c["tag"],Counter())
        own,rival=c["own"],c["rival"]
        loss=rival["score"]>=own["score"]
        count.update(n=1,loss=int(loss),wrong=int(bool(c["ridge"]) and c["ridge"]!=c["label"]))
        for k in ("own","rival"):
            r=c[k]
            if r["tag"]==c["tag"]:
                count[k+"_shared"]+=1
                count[k+"_shared_loss"]+=int(loss)
            if 0<r["same"]<r["pool"]:
                count[k+"_mixed"]+=1
                count[k+"_observed"]+=int(r["tag"]==c["tag"])
                count[k+"_expected"]+=r["same"]/r["pool"]
        if c["complete"]:
            new=rival["alternative"]["score"]>=own["alternative"]["score"]
            count.update(eligible=1,recovered=int(loss and not new),lost=int(not loss and new))
    return result


def run(source,cache,archive,prior,tags,check):
    import numpy as np
    start=time.monotonic()
    base,rows,matrix,_,_,verify=training_inputs(source,check)
    data,report,support,notes=map(checked,(cache,archive,prior,tags))
    features=np.asarray(data["data"])
    lighting=notes["lighting"]
    if (notes["selection"]!=digest(rows) or data["source"]!=digest(base)
            or data["config"]!=CONFIG or sha256(features.tobytes()).hexdigest()!=report["features"]
            or support["source"]!=digest(report) or report["version"]!=base["version"]
            or set(lighting)!={r["id"] for r in rows if r["label"] in NAMES}
            or not set(lighting.values())<=set("MSDO")):
        raise ValueError("Changed training inputs")
    vectors=blend(matrix,features,"middle")
    original={c["id"]:c for c in support["cases"]}
    cases=[]
    for day in sorted({r["day"] for r in rows}):
        check()
        fit,test=select(rows,day,None,"baseline")
        train=[rows[i] for i in fit]
        for i,scores in zip(test,vectors[test]@vectors[fit].T,strict=True):
            r=rows[i]
            if r["label"] in NAMES:
                cases.append(compare(train,scores,r,lighting,original[r["id"]]))
    stats=summarize(cases)
    verify()
    output=dict(version=base["version"],source=digest([support,notes]),cases=cases,stats=stats,
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    key=digest(output)
    check()
    save(source.parent/("lighting-matches-"+key[:16]+".json"),output|dict(checksum=key))
    print(key[:16],output["elapsed_s"])
    for k,v in stats.items():
        print(k,dict(v))


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:]),check)
