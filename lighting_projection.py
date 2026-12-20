"""Remove shared within-goat lighting directions learned from other training days."""
from collections import defaultdict
from datetime import datetime,UTC
from hashlib import sha256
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
from vertical_coat import CONFIG,blend,summarize


def basis(train,vectors,lighting):
    import numpy as np
    groups=defaultdict(lambda:defaultdict(list))
    for r,v in zip(train,vectors,strict=True):
        if r["split"]!="train":
            raise ValueError("Training references only")
        if r["label"] in NAMES:
            groups[r["label"],r["day"]][lighting[r["id"]]].append(v)
    contrasts=[]
    counts={}
    for tag in "DSM":
        differences=[np.mean(g[tag],axis=0)-np.mean(g["O"],axis=0)
                     for g in groups.values() if tag in g and "O" in g]
        if not differences:
            raise ValueError("Missing within-goat lighting contrast")
        counts[tag]=len(differences)
        contrasts.append(np.mean(differences,axis=0))
    if np.linalg.matrix_rank(contrasts)!=3:
        raise ValueError("Dependent lighting contrasts")
    return np.linalg.qr(np.stack(contrasts).T)[0],counts


def project(vectors,q):
    import numpy as np
    result=vectors-(vectors@q)@q.T
    norms=np.linalg.norm(result,axis=1,keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms<1e-10):
        raise ValueError("Degenerate residual")
    return result/norms


def trial(rows,vectors,marks,lighting,check,omit=None):
    guesses=[None]*len(rows)
    models={}
    for day in sorted({r["day"] for r in rows}):
        train,test=select(rows,day,None,"baseline")
        if omit:
            train=[i for i in train if rows[i]["label"]!=omit]
            test=[i for i in test if rows[i]["label"]==omit]
        if not test:
            continue
        check()
        gallery=[rows[i] for i in train]
        q,counts=basis(gallery,vectors[train],lighting)
        model,preds=predict(gallery,project(vectors[train],q),project(vectors[test],q),
                            [marks[i] for i in test])
        models[day]=dict(model=model,projection=sha256(q.tobytes()).hexdigest(),counts=counts)
        for i,p in zip(test,preds,strict=True):
            guesses[i]=p
    return models,guesses


def run(source,cache,archive,tags,mode,check):
    import numpy as np
    start=time.monotonic()
    base,rows,matrix,marks,_,verify=training_inputs(source,check)
    data,report,notes=map(checked,(cache,archive,tags))
    features=np.asarray(data["data"])
    if (data["source"]!=digest(base) or notes["selection"]!=digest(rows) or
            data["config"]!=CONFIG or sha256(features.tobytes()).hexdigest()!=report["features"]
            or report["version"]!=base["version"] or mode not in ("known","unknown")):
        raise ValueError("Changed training inputs")
    vectors=blend(matrix,features,"middle")
    lighting=notes["lighting"]
    models={}
    if mode=="known":
        models,guesses=trial(rows,vectors,marks,lighting,check)
    else:
        guesses=[None]*len(rows)
        for name in NAMES:
            models[name],preds=trial(rows,vectors,marks,lighting,check,name)
            for i,r in enumerate(rows):
                if r["label"]==name:
                    guesses[i]=preds[i]
    keep=[i for i,r in enumerate(rows) if mode=="known" or r["label"] in NAMES]
    parts=[lighting.get(rows[i]["id"],"other") for i in keep]
    stats=summarize([rows[i] for i in keep],parts,[guesses[i] for i in keep])
    verify()
    output=dict(source=digest([report,notes]),version=base["version"],seed=None,mode=mode,
                models=models,predictions=guesses,stats=stats,timestamp=datetime.now(UTC).isoformat(),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                elapsed_s=round(time.monotonic()-start,3))
    key=digest(output)
    check()
    save(source.parent/("projection-"+mode+"-"+key[:16]+".json"),output|dict(checksum=key))
    print(key[:16],output["elapsed_s"])
    for method,v in stats.items():
        print(method,[(n,v[n]["correct"],v[n]["wrong"]) for n in ("all",*NAMES,"D","S","M","O")])


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:5]),sys.argv[5],check)
