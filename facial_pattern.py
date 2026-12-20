"""Measure local light markings against darker coat on held-out training heads."""
from datetime import datetime,UTC
from io import BytesIO
from pathlib import Path
import json
import subprocess
import time

from dashboard import ROOT,Store
from day_curve import training_inputs
from exposure_review import checked
from fit_guard import diagnostic
from paired_heads import folds
from paired_coat import CONFIG as FIT
from recognition import digest
from replay_inputs import read_crops
from reviewed_dataset import save


CONFIG=dict(size=48,radii=[2,4,8],thresholds=[32,80,128],grid=4)


def features(rgb):
    """Two-sided contrast along horizontal, vertical and diagonal axes without wrap."""
    import numpy as np
    if (rgb.shape!=(48,48,3) or not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>255):
        raise ValueError("Invalid face input")
    pale=rgb.min(2).astype(float)
    dark=rgb.max(2).astype(float)
    responses=[]
    for k in CONFIG["radii"]:
        for dx,dy in ((k,0),(0,k),(k,k),(-k,k)):
            x,y=abs(dx),abs(dy)
            mid=pale[y:48-y,x:48-x]
            a=dark[y+dy:48-y+dy,x+dx:48-x+dx]
            b=dark[y-dy:48-y-dy,x-dx:48-x-dx]
            contrast=np.zeros((48,48))
            contrast[y:48-y,x:48-x]=mid-np.maximum(a,b)
            responses.append(contrast)
    # Combine diagonal directions before pooling so a left-right flip has no effect.
    values=np.stack(responses).reshape(3,4,48,48)
    maps=np.concatenate((values[:,:2],values[:,2:].max(1,keepdims=True)),axis=1)
    masks=maps[...,None]>=CONFIG["thresholds"]
    cells=masks.reshape(3,3,4,12,4,12,3).mean((3,5))
    folded=(cells[:,:,:,:2]+cells[:,:,:,3:1:-1])/2
    return dict(pooled=np.sqrt(cells.mean((2,3))).ravel(),spatial=np.sqrt(folded).ravel())


def patches(raw,regions):
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(raw),formats=["PNG"]) as image:
        result={}
        for name,box in regions.items():
            if box is None:
                continue
            if not (len(box)==4 and all(type(v)==int for v in box)
                    and 0<=box[0]<box[2]<=image.width and 0<=box[1]<box[3]<=image.height):
                raise ValueError("Invalid region")
            patch=image.crop(box).convert("RGB").resize((48,48),Image.Resampling.BOX)
            result[name]=features(np.asarray(patch))
        return result


def run(source,annotations,location,reference,check):
    start=time.monotonic()
    base,gallery,_,_,_,verify=training_inputs(source,check)
    tags,loc,prior=map(checked,(annotations,location,reference))
    rows=[r for r in gallery if r["label"] in ("Cosmo","Nova")]
    ids=[r["id"] for r in rows]
    if (prior["ids"]!=ids or prior["locator"]!=digest(loc) or prior["config"]!=FIT
            or not loc["source"]==prior["source"]==digest([tags,base])
            or tags["selection"]!=digest(gallery) or set(ids)!=set(tags["boxes"])):
        raise ValueError("Unmatched sources")
    predictions={p["id"]:p["box"] for p in loc["location"]["predictions"] if p["method"]=="mined"}
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    boxes=tags["boxes"]
    values=[patches(raw,dict(manual=boxes[r["id"]],auto=predictions[r["id"]]))
            for r,raw in read_crops(store,rows,check)]
    trials={}
    for method in ("pooled","spatial"):
        manual={i:v["manual"][method] for i,v in enumerate(values) if "manual" in v}
        auto={i:v["auto"][method] for i,v in enumerate(values)}
        trial=folds(rows,boxes,manual,auto,check)
        if digest(trial["pairs"])!=digest(prior["pairs"]):
            raise ValueError("Changed pair set")
        trials[method]=trial
        for scope in ("manual","auto"):
            correct=[(r["label"]=="Nova")==bool(s[scope]>0)
                     for r,s in zip(rows,trial["scores"],strict=True) if boxes[r["id"]]]
            print(method,scope,sum(correct),len(correct))
    verify()
    report=dict(config=CONFIG,fit=FIT,source=digest(prior),ids=ids,trials=trials,
                seed=None,version=base["version"],timestamp=datetime.now(UTC).isoformat(),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                elapsed_s=round(time.monotonic()-start,3))
    key=digest(report)
    save(source.parent/("facial-pattern-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:]),check)
