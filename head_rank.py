"""Train one balanced head locator per date, then rank within-photo differences."""
from collections import Counter
from datetime import datetime,UTC
import json
from pathlib import Path
import subprocess
import time

from dashboard import ROOT,Store
from day_curve import training_inputs
from exposure_review import checked
from fit_guard import diagnostic
from head_location import CONFIG,align_patches,overlaps,windows
from recognition import digest
from recurring_views import select
from replay_inputs import read_crops
from reviewed_dataset import save
from tracking import area

RECIPE=dict(negative=.2,positive=.5,ridge=.01,hard=3,positive_window="best")


def balanced(data):
    """One best eligible window per clear photo. One unit of negative mass per photo."""
    import numpy as np
    positives=[]
    negatives=[]
    for x,y in data:
        best=int(y.argmax())
        if y[best]>=RECIPE["positive"]:
            positives.append(x[best])
        neg=x[y<=RECIPE["negative"]]
        if len(neg):
            negatives.append(neg)
    if not positives or not negatives:
        raise ValueError("Need both classes")
    p=np.stack(positives)
    center=(p.mean(0)+np.mean([n.mean(0) for n in negatives],axis=0))/2
    a=p-center
    gram=.5*a.T@a/len(a)
    for n in negatives:
        b=n-center
        gram+=.5*(b.T@b)/(len(n)*len(negatives))
    gram.flat[::len(gram)+1]+=RECIPE["ridge"]
    weights=np.linalg.solve(gram,.5*a.mean(0))
    return weights,float(.5-center@weights)


def rank(data,w):
    """Fit the score difference to one on hard negatives from the same photo."""
    import numpy as np
    diffs=[]
    for x,y in data:
        best=int(y.argmax())
        neg=x[y<=RECIPE["negative"]]
        if y[best]<RECIPE["positive"] or len(neg)<RECIPE["hard"]:
            continue
        idx=np.argsort(-(neg@w),kind="stable")[:RECIPE["hard"]]
        diffs.append(x[best]-neg[idx])
    if not diffs:
        raise ValueError("No training contrasts")
    d=np.vstack(diffs)
    gram=d.T@d/len(d)
    gram.flat[::len(gram)+1]+=RECIPE["ridge"]
    return np.linalg.solve(gram,d.mean(0))


def compare(rows,boxes,data,check,export=None):
    import numpy as np
    models={}
    out=[]
    for day in sorted({r["day"] for r in rows}):
        check()
        train,test=select(rows,day,None,"baseline")
        examples=[data[i][1:] for i in train]
        w,b=balanced(examples)
        v=rank(examples,w)
        models[day]=digest(dict(train=[rows[i]["id"] for i in train],w=w.tolist(),b=b,v=v.tolist()))
        if export is not None:
            export[day]=dict(train=[rows[i]["id"] for i in train],w=w.tolist(),b=b,v=v.tolist())
        for i in test:
            key=rows[i]["id"]
            candidates,x,y=data[i]
            result=dict(id=key,visible=bool(boxes[key]))
            for method,scores in (("balanced",x@w+b),("rank",x@v)):
                j=int(scores.argmax())
                result[method]=dict(box=candidates[j].tolist(),iou=float(y[j]),score=float(scores[j]))
            out.append(result)
    return models,out


def summary(cases,boxes,method):
    counts=Counter()
    for c in cases:
        if c["visible"]:
            p=c[method]
            counts.update(visible=1,hits=int(p["iou"]>=.5),disjoint=int(p["iou"]==0),
                          large=int(area(p["box"])>=2*area(boxes[c["id"]])),
                          small=int(2*area(p["box"])<=area(boxes[c["id"]])))
    return counts


def run(source,annotations,locator,check):
    import numpy as np
    start=time.monotonic()
    base,gallery,_,_,_,verify=training_inputs(source,check)
    tags,loc=map(checked,(annotations,locator))
    rows=[r for r in gallery if r["label"] in ("Cosmo","Nova")]
    boxes=tags["boxes"]
    if (tags["selection"]!=digest(gallery) or loc["source"]!=digest([tags,base])
            or loc["location"]["config"]!=CONFIG|dict(aligned=True)
            or len(rows)>160 or set(boxes)!={r["id"] for r in rows}):
        raise ValueError("Mismatch with archived training selection")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    data=[]
    for row,raw in read_crops(store,rows,check):
        candidates,positions,hog=windows(raw)
        size=tuple(int.from_bytes(raw[i:i+4],"big") for i in (16,20))
        x=np.hstack([positions,align_patches(hog,candidates,size[0])])
        data.append((candidates,x,overlaps(candidates,boxes[row["id"]],size)))
    models,cases=compare(rows,boxes,data,check)
    verify()
    totals={m:summary(cases,boxes,m) for m in ("balanced","rank")}
    report=dict(version=base["version"],source=digest(loc),cases=cases,models=models,summary=totals,
                config=RECIPE,seed=None,revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3))
    key=digest(report)
    save(source.parent/("head-rank-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"],totals)


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:]),check)
