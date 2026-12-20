"""Change only query head placement under the original paired marking classifiers."""
from datetime import datetime,UTC
from pathlib import Path
import json
import subprocess
import time

from dashboard import ROOT,Store
from day_curve import training_inputs
from exposure_review import checked
from facial_pattern import CONFIG,patches
from fit_guard import diagnostic
from paired_heads import folds
from recognition import digest
from replay_inputs import read_crops
from reviewed_dataset import save


def locations(tags,loc,rank,method):
    if rank["source"]!=digest(loc) or loc["location"]["selection"]!=digest(tags["boxes"]):
        raise ValueError("Locator selection changed")
    if method in ("combined","mined"):
        items=[(p["id"],p) for p in loc["location"]["predictions"] if p["method"]==method]
    elif method in ("balanced","rank"):
        items=[(p["id"],p[method]) for p in rank["cases"]]
    else:
        raise ValueError("Unknown locator")
    if len(items)!=len(tags["boxes"]) or set(dict(items))!=set(tags["boxes"]):
        raise ValueError("Incomplete head comparison")
    return dict(items)


def run(source,annotations,location,rank_path,reference,prior_path,method,check):
    start=time.monotonic()
    base,gallery,_,_,_,verify=training_inputs(source,check)
    tags,loc,rank,heads,prior=map(checked,(annotations,location,rank_path,reference,prior_path))
    rows=[r for r in gallery if r["label"] in ("Cosmo","Nova")]
    if (prior["ids"]!=[r["id"] for r in rows] or prior["config"]!=CONFIG or
            prior["source"]!=digest(heads) or heads["locator"]!=digest(loc)
            or loc["source"]!=digest([tags,base]) or tags["selection"]!=digest(gallery)):
        raise ValueError("Unmatched training sources")
    boxes=tags["boxes"]
    selected=locations(tags,loc,rank,method)
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    samples=[patches(raw,dict(manual=boxes[r["id"]],auto=selected[r["id"]]["box"]))
             for r,raw in read_crops(store,rows,check)]
    trials={}
    for k,previous in prior["trials"].items():
        manual={i:v["manual"][k] for i,v in enumerate(samples) if "manual" in v}
        auto={i:v["auto"][k] for i,v in enumerate(samples)}
        result=folds(rows,boxes,manual,auto,check)
        if (result["models"]!=previous["models"] or digest(result["pairs"])!=digest(previous["pairs"])
                or any(p["manual"]!=q["manual"] for p,q in zip(result["scores"],previous["scores"],strict=True))):
            raise ValueError("Identity model changed")
        trials[k]=[s["auto"] for s in result["scores"]]
        for visible in (True,False):
            sample=[(r,x) for r,x in zip(rows,trials[k]) if bool(boxes[r["id"]])==visible]
            print(k,visible,sum((r["label"]=="Nova")==bool(x>0) for r,x in sample),len(sample))
    verify()
    record=dict(method=method,source=digest([rank,prior]),trials=trials,version=base["version"],
                timestamp=datetime.now(UTC).isoformat(),revision=subprocess.check_output(
                    ["git","rev-parse","HEAD"],text=True).strip(),elapsed_s=round(time.monotonic()-start,3))
    key=digest(record)
    save(source.parent/("rank-identity-"+method+"-"+key[:16]+".json"),record|dict(checksum=key))
    print(method,key[:16],record["elapsed_s"])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:7]),sys.argv[7],check)
