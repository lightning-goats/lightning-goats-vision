"""Test vertical coat transitions in day-held-out training views."""
from collections import Counter
from datetime import datetime,UTC
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

from coat_probe import pixels
from coat_ridge import folds
from dashboard import ROOT,Store
from day_curve import training_inputs
from exposure_review import checked
from fit_guard import diagnostic
from recognition import digest
from replay_inputs import read_crops
from reviewed_dataset import save

CONFIG=dict(edges=[40,70,100,145,180],neutral=40,offsets=[4,10],
            bands=[[16,32],[32,48]],mass=.25)


def transitions(rgb):
    """Joint brightness and neutrality of upper/lower pixel pairs at fixed offsets."""
    import numpy as np
    if rgb.shape!=(48,48,3) or not np.isfinite(rgb).all():
        raise ValueError("Expected a finite inner crop")
    codes=np.searchsorted(CONFIG["edges"],rgb.mean(axis=2),side="right")
    codes+=6*(np.ptp(rgb,axis=2)>CONFIG["neutral"])
    result=[]
    for start,end in CONFIG["bands"]:
        parts=[]
        for gap in CONFIG["offsets"]:
            pair=12*codes[start-gap:end-gap]+codes[start:end]
            parts.append(np.sqrt(np.bincount(pair.ravel(),minlength=144)/pair.size))
        result.append(np.concatenate(parts)/np.sqrt(len(parts)))
    return np.stack(result)


def blend(matrix,features,region):
    import numpy as np
    if region not in ("middle","lower","both") or features.shape!=(len(matrix),2,288):
        raise ValueError("Invalid region or matrix")
    v=features.reshape(len(matrix),-1)/np.sqrt(2) if region=="both" else features[:,int(region=="lower")]
    mass=CONFIG["mass"]
    return np.hstack([np.sqrt(1-mass)*matrix,np.sqrt(mass)*v])


def groups(rows,herd):
    if len(rows)>320 or any(r["split"]!="train" for r in rows):
        raise ValueError("Training gallery only")
    indexed={r["id"]:r for r in rows}
    flags={}
    for c in herd["cases"]:
        r=indexed.get(c["id"])
        if (not r or c["id"] in flags or r["label"]!=c["label"] or r["day"]!=c["day"]):
            raise ValueError("Different head queries")
        flags[c["id"]]=("unclear" if not c["manual"] else
                         "miss" if c["before"]["balanced"]["iou"]<.5 else "hit")
    return [flags.get(r["id"],"unmarked") for r in rows]


def summarize(rows,parts,predictions):
    counts={}
    for r,part,p in zip(rows,parts,predictions,strict=True):
        for method in ("ridge","agreement","daily"):
            call=p[method][0] if p[method] else None
            for key in ("all",part,r["label"]):
                count=counts.setdefault(method,{}).setdefault(key,Counter())
                count.update(n=1,correct=int(call==r["label"]),wrong=int(bool(call) and call!=r["label"]))
            if call and call!=r["label"]:
                counts[method].setdefault(call,Counter())["false_calls"]+=1
    return counts


def run(source,herd_path,cache,check):
    import numpy as np
    start=time.monotonic()
    base,rows,matrix,marks,_,verify=training_inputs(source,check)
    herd=checked(herd_path)
    if herd["version"]!=base["version"]:
        raise ValueError("Different export")
    parts=groups(rows,herd)
    if cache is None:
        config=json.loads((ROOT/"config.json").read_text())
        store=Store(ROOT/config["database"],config)
        features=np.stack([transitions(pixels(raw)[0]) for _,raw in read_crops(store,rows,check)])
        verify()
        cached=dict(source=digest(base),config=CONFIG,data=features.tolist(),
                    revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
        key=digest(cached)
        check()
        save(source.parent/("vertical-input-"+key[:16]+".json"),cached|dict(checksum=key))
        print(key[:16],round(time.monotonic()-start,3))
        return
    cached=checked(cache)
    if cached["source"]!=digest(base) or cached["config"]!=CONFIG:
        raise ValueError("Changed feature cache")
    features=np.asarray(cached["data"],dtype=float)
    report=dict(version=base["version"],source=digest([base,herd]),seed=None,config=CONFIG,
                features=sha256(features.tobytes()).hexdigest(),results={},summary={})
    for region in ("original","middle","lower","both"):
        check()
        vectors=matrix if region=="original" else blend(matrix,features,region)
        result=folds(rows,vectors,marks,check)
        if region=="original" and digest(result)!=digest(base["results"]["none"]):
            raise ValueError("Changed reference predictions")
        report["results"][region]=result
        stats=summarize(rows,parts,result["predictions"])
        report["summary"][region]=stats
        print(region,[(k,[(v[k]["correct"],v[k]["wrong"]) for v in stats.values()])
                      for k in ("all","miss","unclear","Rowan","Dexter")],flush=True)
    verify()
    report.update(timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3),
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    key=digest(report)
    check()
    save(source.parent/("vertical-coat-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:3]),Path(sys.argv[3]) if len(sys.argv)>3 else None,check)
