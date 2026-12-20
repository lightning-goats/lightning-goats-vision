"""Check ridge names against simultaneous training examples of each pair."""
from collections import Counter,defaultdict
from datetime import UTC,datetime
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import subprocess
import time

from day_curve import training_inputs
from exposure_review import checked
from fit_guard import diagnostic
from paired_coat import fit,CONFIG
from recognition import digest,NAMES
from recurring_views import select
from reviewed_dataset import save
from vertical_coat import blend


def pairs(rows,eligible):
    groups=defaultdict(dict)
    for i in eligible:
        r=rows[i]
        if r["split"]!="train":
            raise ValueError("Training only")
        if r["label"] in NAMES:
            group=groups[r["session"],r["captured_utc"]]
            if r["label"] in group:
                raise ValueError("Repeated identity")
            group[r["label"]]=i
    for a,b in combinations(NAMES,2):
        yield a,b,[(g[a],g[b]) for g in groups.values() if a in g and b in g]


def contrasts(rows,matrix,check):
    import numpy as np
    models={}
    evidence=[{n:{} for n in NAMES} for _ in rows]
    for day in sorted({r["day"] for r in rows}):
        check()
        train,test=select(rows,day,None,"baseline")
        models[day]={}
        for a,b,matched in pairs(rows,train):
            if len(matched)<2:
                raise ValueError("Too few eligible pairs")
            ix=[i for m in matched for i in m]
            key,scores=fit(matrix[ix],matrix[test])
            if not np.isfinite(scores).all():
                raise ValueError("Invalid contrast")
            models[day][a+"-"+b]=dict(model=key,pairs=len(matched),
                                       selection=digest([rows[i]["id"] for i in ix]))
            for i,v in zip(test,scores,strict=True):
                evidence[i][a][b]=-float(v)
                evidence[i][b][a]=float(v)
    return models,evidence


def accepts(pred,table,omit=None):
    if not pred:
        return False
    winner=pred[0]
    rivals=set(NAMES)-{winner,omit}
    if winner==omit or not rivals<=table[winner].keys():
        raise ValueError("Bad candidate or incomplete comparison")
    return all(table[winner][r]>0 for r in rivals)


def score(rows,claims,scores,unknown):
    counts=defaultdict(Counter)
    for row,p,table in zip(rows,claims,scores,strict=True):
        actual=row["label"]
        for method in ("ridge","daily","agreement"):
            if p[method]:
                for mode,passed in (("base",True),("pairs",accepts(p[method],table))):
                    if passed:
                        call=p[method][0]
                        counts[method+"_"+mode].update(right=int(actual==call),wrong=int(actual!=call),
                            rowan=int(actual==call=="Rowan"),false_rowan=int(call=="Rowan" and actual!=call))
            if actual in NAMES:
                proposal=unknown[actual][row["id"]][method]
                if proposal:
                    counts[method+"_base"]["unseen"]+=1
                    counts[method+"_pairs"]["unseen"]+=int(accepts(proposal,table,actual))
    return counts


def run(source,cache,archive,prior,omissions,check):
    import numpy as np
    start=time.monotonic()
    base,rows,matrix,marks,_,verify=training_inputs(source,check)
    data,report,support,missing=map(checked,(cache,archive,prior,omissions))
    features=np.asarray(data["data"])
    if (data["source"]!=digest(base) or sha256(features.tobytes()).hexdigest()!=report["features"]
            or support["source"]!=digest(report) or missing["source"]!=digest(data)
            or missing["arm"]!="middle" or report["version"]!=base["version"]):
        raise ValueError("Changed trials")
    unknown={n:{q["id"]:q["prediction"] for q in v["queries"]} for n,v in missing["result"].items()}
    claims=report["results"]["middle"]["predictions"]
    models,scores=contrasts(rows,blend(matrix,features,"middle"),check)
    stats=score(rows,claims,scores,unknown)
    verify()
    result=dict(version=base["version"],source=digest([support,missing]),config=CONFIG,models=models,
                seed=None,scores={r["id"]:s for r,s in zip(rows,scores,strict=True)},stats=stats,
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    key=digest(result)
    check()
    save(source.parent/("herd-pairs-"+key[:16]+".json"),result|dict(checksum=key))
    print(key[:16],result["elapsed_s"],stats)


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:]),check)
