"""Inspect nearest rivals and delete supporting sessions on the middle-band fit."""
from collections import Counter
from datetime import datetime,UTC
from hashlib import sha256
from pathlib import Path
import subprocess
import time

from coat_ridge import predict
from day_curve import training_inputs
from exposure_review import checked
from fit_guard import diagnostic
from receipt_influence import audit
from recognition import digest,NAMES
from recurring_views import select
from reviewed_dataset import save
from vertical_coat import CONFIG,blend


def evidence(train,scores,actual):
    if any(r["split"]!="train" for r in train):
        raise ValueError("Training references only")
    ranked=sorted(zip(train,map(float,scores),strict=True),key=lambda t:-t[1])
    same=next((r,v) for r,v in ranked if r["label"]==actual)
    rival=next((r,v) for r,v in ranked if r["label"]!=actual and r["label"] in NAMES)
    contrary=next(v for r,v in ranked if r["label"]!=actual)
    ahead=[r for r,v in ranked if v>contrary]
    def ref(pair):
        r,v=pair
        return dict(id=r["id"],label=r["label"],day=r["day"],similarity=v)
    return dict(own=ref(same),rival=ref(rival),lead=same[1]-rival[1],
                sessions=len({r["session"] for r in ahead}),days=len({r["day"] for r in ahead}))


def replay(rows,vectors,marks,prior,check):
    cases=[]
    for day in sorted({r["day"] for r in rows}):
        check()
        fit,test=select(rows,day,None,"baseline")
        train=[rows[i] for i in fit]
        model,preds=predict(train,vectors[fit],vectors[test],[marks[i] for i in test])
        if (model!=prior["models"][day] or
                digest(preds)!=digest([prior["predictions"][i] for i in test])):
            raise ValueError("Changed reference fit")
        support=audit(train,vectors[fit],vectors[test],[p["ridge"] for p in preds],check)
        similarities=vectors[test]@vectors[fit].T
        for i,p,s,scores in zip(test,preds,support,similarities,strict=True):
            r=rows[i]
            case=dict(id=r["id"],label=r["label"],day=day,pred=p,support=s)
            if r["label"] in NAMES:
                case.update(evidence(train,scores,r["label"]))
            cases.append(case)
    return cases


def measure(cases):
    counts={}
    for c in cases:
        p=c["pred"]
        for method in ("ridge","agreement","daily"):
            if not p[method]:
                continue
            for gate in ("original","switches","failed"):
                if gate!="original" and c["support"][gate]:
                    continue
                correct=p[method][0]==c["label"]
                count=counts.setdefault(method+"_"+gate,Counter())
                count.update(right=int(correct),wrong=int(not correct),
                             rowan=int(correct and c["label"]=="Rowan"),
                             false_rowan=int(not correct and p[method][0]=="Rowan"))
    return counts


def run(source,heads,cache,archive,check):
    import numpy as np
    start=time.monotonic()
    base,rows,matrix,marks,_,verify=training_inputs(source,check)
    herd,data,report=map(checked,(heads,cache,archive))
    features=np.asarray(data["data"])
    if (data["source"]!=digest(base) or report["source"]!=digest([base,herd]) or
            data["config"]!=CONFIG or report["config"]!=CONFIG or
            sha256(features.tobytes()).hexdigest()!=report["features"]):
        raise ValueError("Changed features")
    cases=replay(rows,blend(matrix,features,"middle"),marks,report["results"]["middle"],check)
    verify()
    output=dict(version=base["version"],source=digest(report),cases=cases,stats=measure(cases),
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    key=digest(output)
    check()
    save(source.parent/("middle-support-"+key[:16]+".json"),output|dict(checksum=key))
    print(key[:16],output["elapsed_s"],output["stats"])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:]),check)
