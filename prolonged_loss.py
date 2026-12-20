"""Extend an observed transfer without changing the reviewed crops or the original replay."""
import json
from pathlib import Path
import subprocess
from datetime import UTC,datetime
from absent_scene import inputs
from exposure_review import checked
from fit_guard import diagnostic
from loss_timing import SETTINGS,simulate,RULES
from recognition import digest
from reviewed_dataset import save


def extend(group,index,method,trial):
    if simulate(group,index,method)!=trial:
        raise ValueError("Different initial replay")
    initial=SETTINGS["missing"]
    extended=simulate(group,index,method,missing_ticks=25)
    for k in RULES:
        before=trial["metrics"][k]["transfers"]
        after=extended["metrics"][k]["transfers"]
        if before!=[v for v in after if v["tick"]<initial]:
            raise ValueError("Unstable prefix")
    return extended


def run(path,previous,source,check):
    prior=checked(previous)
    parent=checked(source)
    base,_,_,_,groups,raw,verify=inputs(path,check)
    if (prior["settings"]!=SETTINGS or prior["method"]!="agreement" or
            prior["source"]!=digest(parent) or digest(base)!=parent["source"]
            or parent["models"]!=raw["models"]):
        raise ValueError("Changed fit")
    trials={t["id"]:t for t in prior["trials"] if t["metrics"]["baseline"]["transfers"]}
    results=[]
    for group in groups.values():
        for i,r in enumerate(group):
            if r["id"] in trials:
                check()
                results.append(extend(group,i,"agreement",trials.pop(r["id"])))
    if trials or not results:
        raise ValueError("Unmatched replay")
    verify()
    report=dict(source=digest(prior),missing=25,trials=results,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                timestamp=datetime.now(UTC).isoformat())
    key=digest(report)
    save(path.parent/("prolonged-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16])
    for t in results:
        print(t["name"],[t["metrics"][k]["counts"]["transfers"] for k in RULES])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:]),check)
