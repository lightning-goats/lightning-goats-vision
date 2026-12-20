"""Check fixed head contrast vetoes on archived validation Nova claims after holds."""
from datetime import UTC,datetime
import json
from pathlib import Path
import subprocess
import time

from coat_validation import partition
from dashboard import ROOT,Store
from day_curve import training_inputs
from exposure_review import checked
from facial_pattern import CONFIG,patches
from fit_guard import diagnostic
from head_location import locate
from paired_coat import fit,pairs,CONFIG as FIT
from proposal_identity import receipts,measure
from recognition import digest
from replay_inputs import read_crops
from reviewed_dataset import save


def evaluate(rows,calls,scores):
    if (any(r["split"]!="validation" for r in rows) or len(calls)!=len(rows)
            or {r["id"] for r,c in zip(rows,calls) if c=="Nova"}!=set(scores)):
        raise ValueError("Expected exactly the validation Nova calls")
    return measure(rows,[c if c!="Nova" or scores[r["id"]]>0 else None
                         for r,c in zip(rows,calls)])


def run(source,tags_path,prior_path,stage,check):
    import numpy as np
    start=time.monotonic()
    base,gallery,_,_,_,verify=training_inputs(source,check)
    tags,prior=map(checked,(tags_path,prior_path))
    if (not prior["validation"] or prior["source"]!=digest(base)
            or tags["selection"]!=digest(gallery)):
        raise ValueError("Different training or validation inputs")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    _,queries=partition(*[json.loads((source.parent/n).read_text()) for n in ("manifest.json","similarity.json")])
    rows,_=receipts(store,queries)
    lookup={q["id"]:q for q in queries}
    claims={c["id"]:c["name"] for c in prior["cases"]}
    calls=[claims.get(r["id"]) for r in rows]
    if measure(rows,calls)!=prior["results"]["original"]:
        raise ValueError("Baseline mismatch")
    selected=[lookup[r["canonical"]]|dict(id=r["id"]) for r,n in zip(rows,calls) if n=="Nova"]
    refs=[r for r in gallery if r["label"] in ("Cosmo","Nova")]
    train={r["id"] for r in refs}
    test={r["id"] for r in selected}
    if (train!=set(tags["boxes"]) or len(test)!=len(selected) or
            any({r[k] for r in refs}&{s[k] for s in selected} for k in ("session","related_group","day","id"))):
        raise ValueError("Invalid validation split")
    origin=digest([tags,prior,rows,refs])
    report=dict(source=origin,config=CONFIG,fit=FIT,version=base["version"],seed=None,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                timestamp=datetime.now(UTC).isoformat())
    if stage=="locate":
        raw={r["id"]:b for r,b in read_crops(store,refs+selected,check)}
        boxes=tags["boxes"]|dict.fromkeys(test)
        loc=locate(refs+selected,boxes,raw.__getitem__,check,references=train,queries=test,
                   aligned=True,validation=True)
        report.update(stage="locate",models=loc["models"],predictions=[
            dict(id=p["id"],box=p["box"],score=p["score"]) for p in loc["predictions"] if p["method"]=="mined"])
    else:
        loc=checked(Path(stage))
        if loc["source"]!=origin or loc["stage"]!="locate":
            raise ValueError("Changed location inputs")
        auto={p["id"]:p["box"] for p in loc["predictions"]}
        if set(auto)!=test:
            raise ValueError("Missing head predictions")
        boxes=tags["boxes"]
        training=[refs[i] for a,b in pairs(refs) if boxes[refs[a]["id"]] and boxes[refs[b]["id"]] for i in (a,b)]
        features=[patches(raw,{"head":(boxes|auto)[r["id"]]})["head"]
                  for r,raw in read_crops(store,training+selected,check)]
        report.update(stage="score",locator=digest(loc),trials={})
        for method in ("pooled","spatial"):
            check()
            x=np.stack([v[method] for v in features])
            key,s=fit(x[:len(training)],x[len(training):])
            scores={r["id"]:float(v) for r,v in zip(selected,s,strict=True)}
            results=evaluate(rows,calls,scores)
            report["trials"][method]=dict(model=key,scores=scores,results=results)
            print(method,results["correct"],results["wrong"],results["goats"]["Nova"])
    verify()
    if receipts(store,queries)[0]!=rows:
        raise ValueError("Changed validation proposals")
    report["elapsed_s"]=round(time.monotonic()-start,3)
    key=digest(report)
    save(source.parent/("pattern-validation-"+report["stage"]+"-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:4]),sys.argv[4],check)
