"""Predict unclear posture or direction on other training days using crop pixels."""
import argparse
from collections import Counter
from datetime import datetime,UTC
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from dashboard import ROOT,Store
from fit_guard import diagnostic
from head_kernel import RECIPE,distances,kernel_fit
from head_views import inputs
from recognition import digest
from recurring_views import select
from replay_inputs import read_crops
from reviewed_dataset import save

CONFIG = dict(side=48,cells=6,bins=8,ridge=RECIPE["ridge"],threshold=.5,seed=None)


def features(raw):
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(raw),formats=["PNG"]) as image:
        w,h = image.size
        pixel = np.asarray(image.convert("L").resize((48,48),Image.Resampling.BILINEAR),float)
    dy,dx = np.gradient(pixel)
    mag = np.hypot(dx,dy)
    geometry = np.log([w*h,w/h])
    quality = np.r_[geometry,np.percentile(pixel,[10,50,90]),mag.mean(),mag.std()]
    # Average horizontal reflections so facing left and right share evidence.
    bins = np.floor(np.arctan2(dy,dx)*8/np.pi+.5).astype(int)%8
    hist = (np.eye(8)[bins]*mag[:,:,None]).reshape(6,8,6,8,8).mean((1,3))
    hist /= np.sqrt((hist**2).sum(2,keepdims=True)+16)
    folded = (hist+hist[:,::-1,:][:,:,(-np.arange(8))%8])[:,:3,:]
    return dict(size=geometry,quality=quality,gradient=folded.ravel())


def replay(rows,items,vectors,check):
    import numpy as np
    keys = [r["id"] for r in rows]
    by_id = {item["id"]:item for item in items}
    if (not 1<=len(rows)<=160 or len(keys)!=len(set(keys)) or set(keys)!=set(by_id)
            or len(items)!=len(keys) or len(vectors)!=len(keys)
            or any(r["split"]!="train" or r["label"]!=by_id[r["id"]]["name"] for r in rows)):
        raise ValueError("Expected the complete training cohort")
    ordered = [by_id[k] for k in keys]
    groups = np.array([item["group"] for item in ordered])
    edges = groups[:,None]==groups[None,:]
    y = np.array([float(item["pose_days"] is not None) for item in ordered])
    predictions = [dict(id=k,actual=it["name"],clear=bool(target),call=it["call"],scores={})
                   for k,it,target in zip(keys,ordered,y)]
    models = {}
    for day in sorted({r["day"] for r in rows}):
        fit,test = select(rows,day,edges,"exclude")
        models[day] = {}
        for method in ("size","quality","gradient"):
            check()
            x = np.array([v[method] for v in vectors])
            if not np.isfinite(x).all():
                raise ValueError("Invalid crop descriptor")
            if method!="gradient":
                x = (x-x[fit].mean(0))/np.maximum(x[fit].std(0),1e-6)
            scale,alpha,offset = kernel_fit(x[fit],y[fit])
            scores = np.exp(-distances(x[test],x[fit])/scale)@alpha+offset
            models[day][method] = dict(n=len(fit),checksum=digest([CONFIG,[keys[i] for i in fit],
                x[fit].tolist(),scale,alpha.tolist(),offset]))
            for i,value in zip(test,scores,strict=True):
                predictions[i]["scores"][method] = float(value)
    return predictions,models


def summarize(predictions):
    counts = {}
    for method in ("baseline","size","quality","gradient"):
        c = Counter()
        for p in predictions:
            keep = method=="baseline" or p["scores"][method]>=CONFIG["threshold"]
            c[("clear" if p["clear"] else "unclear")+("_kept" if keep else "_removed")]+=1
            if keep and p["call"]:
                c["correct" if p["actual"]==p["call"] else "wrong"]+=1
                if p["call"]=="Rowan":
                    c["rowan_correct" if p["actual"]=="Rowan" else "rowan_wrong"]+=1
        counts[method] = c
    return counts


def run(folder,store,check):
    start = time.monotonic()
    rows,tags,vis,report = inputs(folder,store,check)
    if any(r["split"]!="train" for r in rows) or len(rows)>160:
        raise ValueError("Training only")
    vectors = [features(raw) for _,raw in read_crops(store,rows,check)]
    predictions,models = replay(rows,report["items"],vectors,check)
    summary = summarize(predictions)
    source = digest([tags,vis,report])
    if digest(list(inputs(folder,store,check)[1:]))!=source:
        raise ValueError("Changed source")
    result = dict(source=source,config=CONFIG,models=models,predictions=predictions,summary=summary,
                  timestamp=datetime.now(UTC).isoformat(),elapsed_s=time.monotonic()-start,
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip())
    check()
    save(folder/"pose-gate.json",result|dict(checksum=digest(result)))
    print(json.dumps(summary),result["elapsed_s"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    with diagnostic(args.guarded) as check:
        run(args.folder,Store(ROOT/config["database"],config),check)
