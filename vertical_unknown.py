"""Test whether an unseen goat gets a name from the remaining four."""
from collections import Counter
from datetime import datetime,UTC
from pathlib import Path
import subprocess
import time

from coat_ridge import predict
from day_curve import training_inputs
from exposure_review import checked
from fit_guard import diagnostic
from recognition import digest,NAMES
from recurring_views import select
from reviewed_dataset import save
from vertical_coat import CONFIG,blend


def unknown(rows,vectors,marks,check):
    if len(rows)!=len(vectors) or len(rows)!=len(marks) or len(rows)>320:
        raise ValueError("Invalid training alignment")
    out={}
    for day in sorted({r["day"] for r in rows}):
        fit,test=select(rows,day,None,"baseline")
        for name in NAMES:
            targets=[i for i in test if rows[i]["label"]==name]
            if not targets:
                continue
            check()
            train=[i for i in fit if rows[i]["label"]!=name]
            if not set(NAMES)-{name}<={rows[i]["label"] for i in train}:
                raise ValueError("Missing competitor")
            model,preds=predict([rows[i] for i in train],vectors[train],vectors[targets],
                                [marks[i] for i in targets])
            item=out.setdefault(name,dict(models={},queries=[],votes={}))
            item["models"][day]=model
            for i,p in zip(targets,preds,strict=True):
                item["queries"].append(dict(id=rows[i]["id"],prediction=p))
                for method in ("agreement","ridge","daily"):
                    vote=p[method][0] if p[method] else "withheld"
                    item["votes"].setdefault(method,Counter())[vote]+=1
    return out


def run(source,cache,arm,check):
    import numpy as np
    start=time.monotonic()
    base,rows,matrix,marks,_,verify=training_inputs(source,check)
    data=checked(cache)
    if data["source"]!=digest(base) or data["config"]!=CONFIG:
        raise ValueError("Changed features")
    vectors=matrix if arm=="original" else blend(matrix,np.asarray(data["data"]),arm)
    result=unknown(rows,vectors,marks,check)
    verify()
    report=dict(source=digest(data),version=base["version"],config=CONFIG,arm=arm,seed=None,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3),result=result)
    key=digest(report)
    check()
    save(source.parent/("vertical-unknown-"+arm+"-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"],{n:dict(v["votes"]["agreement"]) for n,v in result.items()})


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],check)
