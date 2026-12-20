"""Measure what adding the other three goats changes on identical training views."""
from collections import Counter
from datetime import UTC,datetime
from pathlib import Path
import subprocess
import time

from day_curve import training_inputs
from exposure_review import checked
from fit_guard import diagnostic
from head_rank import compare,RECIPE
from head_transfer import cohorts,extract
from recognition import digest
from reviewed_dataset import save


def paired(rows,boxes,baseline,new):
    index={r["id"]:r for r in rows}
    cases=[]
    totals={}
    if (len(index)!=len(rows) or any(r["split"]!="train" for r in rows)
            or any(len(batch)!=len(rows) or {c["id"] for c in batch}!=set(index)
                   for batch in (baseline,new))):
        raise ValueError("Changed training queries")
    prior={c["id"]:c for c in baseline}
    for c in new:
        key=c["id"]
        old=prior[key]
        r=index[key]
        manual=boxes[key]
        if c["visible"]!=bool(manual) or old["visible"]!=bool(manual):
            raise ValueError("Visibility changed")
        count=totals.setdefault(r["label"],Counter())
        count.update(clear=int(bool(manual)),unclear=int(not manual))
        for method in ("balanced","rank"):
            if manual:
                before=old[method]["iou"]>=.5
                after=c[method]["iou"]>=.5
                count[method+"_before"]+=int(before)
                count[method+"_after"]+=int(after)
                count[method+"_lost"]+=int(before and not after)
                count[method+"_gained"]+=int(after and not before)
        cases.append(dict(id=key,label=r["label"],day=r["day"],manual=manual,
                          before=old,after=c))
    return cases,totals


def run(source,annotations,previous,locator,archive,transfer,check):
    start=time.monotonic()
    base,gallery,_,_,_,verify=training_inputs(source,check)
    tags,old,loc,rank,extra=map(checked,(annotations,previous,locator,archive,transfer))
    if (loc["source"]!=digest([tags,base]) or rank["source"]!=digest(loc)
            or rank["config"]!=RECIPE or extra["source"]!=digest(rank)):
        raise ValueError("Incompatible archive")
    pair,other=cohorts(gallery,tags,old,rank["models"])
    rows=pair+other
    boxes=old["boxes"]|tags["boxes"]
    data=extract(rows,boxes,check)
    models,new=compare(rows,boxes,data,check)
    cases,summary=paired(rows,boxes,rank["cases"]+extra["cases"],new)
    verify()
    check()
    report=dict(version=base["version"],source=digest(extra),timestamp=datetime.now(UTC).isoformat(),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                seed=None,config=RECIPE,models=models,cases=cases,summary=summary,
                elapsed_s=round(time.monotonic()-start,3))
    key=digest(report)
    save(source.parent/("herd-heads-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"],summary)


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:]),check)
