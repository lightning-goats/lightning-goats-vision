"""Replay two frozen head finders on other goats, withholding each query date."""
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
from head_location import align_patches,overlaps,windows
from head_rank import compare,RECIPE
from recognition import digest
from recurring_views import select
from replay_inputs import read_crops
from reviewed_dataset import save


def cohorts(gallery,tags,old,models):
    pair=[r for r in gallery if r["label"] in ("Cosmo","Nova")]
    other=[r for r in gallery if r["label"] in ("Rowan","Newton","Dexter")
           and r["day"] in models and r["id"] in old["boxes"]]
    if (tags["selection"]!=digest(gallery) or tags["previous"]!=digest(old)
            or set(tags["boxes"])!={r["id"] for r in pair}
            or {r["day"] for r in pair}!=set(models)
            or not other or len(pair)>160 or len(other)>100):
        raise ValueError("Training selection changed")
    for day in models:
        fit,_=select(pair,day,None,"baseline")
        allowed,_=select(pair+other,day,None,"baseline")
        if not set(fit)<=set(allowed):
            raise ValueError("Related query in locator fit")
    return pair,other


def evaluate(rows,data,boxes,weights,models,check):
    import numpy as np
    if {day:digest(m) for day,m in weights.items()}!=models:
        raise ValueError("Locator weights changed")
    totals={}
    cases=[]
    for r,(candidates,x,y) in zip(rows,data,strict=True):
        check()
        m=weights[r["day"]]
        visible=bool(boxes[r["id"]])
        case=dict(id=r["id"],visible=visible,day=r["day"],label=r["label"])
        count=totals.setdefault(r["label"],Counter())
        count.update(clear=int(visible),unclear=int(not visible),possible=int(visible and y.max()>=.5))
        for name,scores in (("balanced",x@m["w"]+m["b"]),("rank",x@m["v"])):
            j=int(scores.argmax())
            case[name]=dict(box=candidates[j].tolist(),iou=float(y[j]),score=float(scores[j]))
            if visible:
                count[name]+=int(y[j]>=.5)
                count[name+"_disjoint"]+=int(y[j]==0)
        cases.append(case)
    return dict(cases=cases,summary=totals)


def extract(rows,boxes,check):
    import numpy as np
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    data=[]
    for row,raw in read_crops(store,rows,check):
        candidates,positions,hog=windows(raw)
        size=tuple(int.from_bytes(raw[i:i+4],"big") for i in (16,20))
        x=np.hstack([positions,align_patches(hog,candidates,size[0])])
        data.append((candidates,x,overlaps(candidates,boxes[row["id"]],size)))
    return data


def run(source,annotations,previous,locator,archive,weights,check):
    start=time.monotonic()
    base,gallery,_,_,_,verify=training_inputs(source,check)
    tags,old,loc,rank=map(checked,(annotations,previous,locator,archive))
    if (loc["source"]!=digest([tags,base]) or rank["source"]!=digest(loc)
            or rank["config"]!=RECIPE):
        raise ValueError("Incompatible archive")
    pair,other=cohorts(gallery,tags,old,rank["models"])
    rows,boxes=(other,old["boxes"]) if weights else (pair,tags["boxes"])
    data=extract(rows,boxes,check)
    if weights:
        frozen=checked(weights)
        if frozen["source"]!=digest(rank):
            raise ValueError("Wrong archive")
        report=evaluate(rows,data,boxes,frozen["weights"],rank["models"],check)
        prefix="head-transfer"
    else:
        export={}
        models,cases=compare(rows,boxes,data,check,export)
        if models!=rank["models"] or cases!=rank["cases"]:
            raise ValueError("Unable to reproduce archived fits")
        report=dict(weights=export)
        prefix="head-frozen"
    verify()
    check()
    report.update(source=digest(rank),version=base["version"],timestamp=datetime.now(UTC).isoformat(),
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  elapsed_s=round(time.monotonic()-start,3))
    key=digest(report)
    save(source.parent/(prefix+"-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"],report.get("summary",{}))


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:6]),Path(sys.argv[6]) if len(sys.argv)>6 else None,check)
