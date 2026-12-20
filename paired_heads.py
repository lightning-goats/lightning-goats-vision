"""Compare manually marked and automatic heads on simultaneous Cosmo and Nova views."""
from datetime import datetime,UTC
from pathlib import Path
import json
import subprocess
import time

from dashboard import ROOT,Store
from day_curve import training_inputs
from exposure_review import checked
from fit_guard import diagnostic
from head_location import locate
from paired_coat import CONFIG,color,fit,pairs
from recognition import digest
from replay_inputs import read_crops
from reviewed_dataset import save


def folds(rows,boxes,manual,auto,check):
    import numpy as np
    matches=[(a,b) for a,b in pairs(rows) if boxes[rows[a]["id"]] and boxes[rows[b]["id"]]]
    scores={}
    models={}
    for day in sorted({r["day"] for r in rows}):
        check()
        test=[i for i,r in enumerate(rows) if r["day"]==day]
        excluded={(k,rows[i][k]) for i in test for k in ("session","related_group")}
        train=[i for pair in matches if all(rows[j]["day"]!=day and
               all((k,rows[j][k]) not in excluded for k in ("session","related_group")) for j in pair)
               for i in pair]
        ref=np.stack([manual[i] for i in train])
        marked=[i for i in test if i in manual]
        key,pred=fit(ref,np.stack([auto[i] for i in test]+[manual[i] for i in marked]))
        models[day]=dict(key=key,pairs=len(train)//2)
        for i,v in zip(test,pred[:len(test)],strict=True):
            scores[i]=dict(auto=float(v),manual=None)
        for i,v in zip(marked,pred[len(test):],strict=True):
            scores[i]["manual"]=float(v)
    return dict(models=models,scores=[scores[i] for i in range(len(rows))],pairs=matches)


def run(source,annotations,stage,check):
    start=time.monotonic()
    base,gallery,_,_,_,verify=training_inputs(source,check)
    tags=checked(annotations)
    rows=[r for r in gallery if r["label"] in ("Cosmo","Nova")]
    boxes=tags["boxes"]
    keys={r["id"] for r in rows}
    if (tags["selection"]!=digest(gallery) or tags["source"]!="assistant" or keys!=set(boxes)
            or len(keys)!=len(rows) or len(rows)>160):
        raise ValueError("Changed training set")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    origin=digest([tags,base])
    revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    report=dict(source=origin,revision=revision,version=base["version"],seed=None,config=CONFIG,
                timestamp=datetime.now(UTC).isoformat(),stage=stage)
    if stage=="locate":
        raw={r["id"]:b for r,b in read_crops(store,rows,check)}
        result=locate(rows,boxes,raw.__getitem__,check,references=keys,queries=keys,aligned=True)
        report["location"]=result
        print(result["summary"])
    elif stage=="whole":
        vectors={i:color(raw) for i,(_,raw) in enumerate(read_crops(store,rows,check))}
        marked={i:v for i,v in vectors.items() if boxes[rows[i]["id"]]}
        report.update(folds(rows,boxes,marked,vectors,check))
        report["ids"]=[r["id"] for r in rows]
    else:
        saved=checked(Path(stage))
        if saved["source"]!=origin or saved["stage"]!="locate":
            raise ValueError("Different head annotations")
        predictions={p["id"]:p for p in saved["location"]["predictions"] if p["method"]=="mined"}
        report.update(stage="score",locator=digest(saved))
        manual,auto={},{}
        for i,(r,raw) in enumerate(read_crops(store,rows,check)):
            k=r["id"]
            if boxes[k]:
                manual[i]=color(raw,box=boxes[k])
            auto[i]=color(raw,box=predictions[k]["box"])
        report.update(folds(rows,boxes,manual,auto,check))
        report["ids"]=[r["id"] for r in rows]
    verify()
    report["elapsed_s"]=round(time.monotonic()-start,3)
    key=digest(report)
    save(source.parent/("pair-"+report["stage"]+"-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],check)
