"""Replay a fixed review budget with identity labels hidden until selection."""
from collections import Counter
from datetime import UTC,datetime
import json
from pathlib import Path
import subprocess
import time

from coat_ridge import CONFIG,predict
from day_curve import training_inputs
from fit_guard import diagnostic
from priority_replay import order
from recognition import NAMES,digest
from reviewed_dataset import save

DATES=("2026-12-15","2026-12-16","2026-12-18","2026-12-19")


def partition(rows,day,test_day):
    if day>=test_day or any(r["split"]!="train" for r in rows):
        raise ValueError("Chronological training dates required")
    past=[i for i,r in enumerate(rows) if r["day"]<day]
    test=[i for i,r in enumerate(rows) if r["day"]==test_day]
    for k in ("session","related_group"):
        seen={}
        for r in rows:
            if seen.setdefault(r[k],r["day"])!=r["day"]:
                raise ValueError("Related dates")
    if not past or not test:
        raise ValueError("Missing dates")
    return past,test


def priorities(past_labels,past,pending,sessions,count):
    """Use only historical labels. Retain one pick per receipt for every arm."""
    import numpy as np
    if (len(past_labels)!=len(past) or len(sessions)!=len(pending)
            or not 1<=count<=len(set(sessions)) or not set(NAMES)<=set(past_labels)):
        raise ValueError("Insufficient references or independent receipts")
    sim=pending@past.T
    scores=np.stack([sim[:,[i for i,v in enumerate(past_labels) if v==n]].max(1)
                     for n in NAMES],axis=1)
    top=np.sort(scores,axis=1)
    gap=top[:,-1]-top[:,-2]
    nearest=sim.max(1)
    result={}
    for mode in ("balanced","uncertain","diverse"):
        picks=[]
        used=set()
        for _ in range(count):
            free=[i for i,s in enumerate(sessions) if s not in used]
            i=(free[0] if mode=="balanced" else
               min(free,key=lambda j:gap[j] if mode=="uncertain" else nearest[j]))
            picks.append(i)
            used.add(sessions[i])
            if mode=="diverse":
                nearest=np.maximum(nearest,pending@pending[i])
        result[mode]=picks
    return result


def run(path,check):
    start=time.monotonic()
    base,rows,matrix,marks,records,verify=training_inputs(path,check)
    ids={r["id"]:i for i,r in enumerate(rows)}
    meta={r["id"]:json.dumps(records[i]) for i,r in enumerate(rows)}
    trials=[]
    for day,test_day in zip(DATES[1:-1],DATES[2:],strict=True):
        check()
        past,test=partition(rows,day,test_day)
        page=order(rows,meta,day,"balanced")
        pool=[ids[r["id"]] for r in page]
        if any(rows[i]["day"]!=day for i in pool):
            raise ValueError("Mixed queue")
        choices=priorities([rows[i]["label"] for i in past],matrix[past],matrix[pool],
                           [rows[i]["session"] for i in pool],20)
        for method,picks in {"prior":[],"all":[i for i,r in enumerate(rows) if r["day"]==day],
                             **{m+str(k):[pool[j] for j in js[:k]]
                                for m,js in choices.items() for k in (10,20)}}.items():
            check()
            fit=sorted(past+picks)
            model,preds=predict([rows[i] for i in fit],matrix[fit],matrix[test],[marks[i] for i in test])
            calls=[p["ridge"][0] if p["ridge"] else None for p in preds]
            actual=[rows[i]["label"] for i in test]
            hits=Counter(a for a,b in zip(actual,calls) if a==b and b)
            errors=Counter(b for a,b in zip(actual,calls) if a!=b and b)
            selected=Counter(rows[i]["label"] for i in picks)
            trials.append(dict(day=day,test_day=test_day,method=method,picks=picks,selected=selected,
                               test=test,actual=actual,calls=calls,hits=hits,errors=errors,model=model))
            print(day,method,sum(hits.values()),sum(errors.values()),hits["Rowan"],selected["Rowan"],flush=True)
    verify()
    report=dict(source=digest(base),config=CONFIG,version=base["version"],seed=None,trials=trials,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3))
    key=digest(report)
    save(path.parent/("review-yield-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(Path(sys.argv[1]),check)
