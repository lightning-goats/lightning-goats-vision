"""Leave one training receipt out at fixed bandwidth for each accepted ridge claim."""
from collections import defaultdict
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import time

from coat_probe import describe
from coat_ridge import CONFIG, predict
from coat_validation import partition
from dashboard import ROOT, Store
from exposure_review import checked
from fit_guard import diagnostic
from proposal_identity import filter_claims, measure, receipts
from recognition import NAMES, digest
from recurring_views import unchanged
from replay_inputs import cached_matrix, read_crops
from reviewed_dataset import snapshot, save
from visibility_audit import flags


def deletions(gram,cross,targets,groups):
    """Exact block deletion for a fixed regularized Gram matrix."""
    import numpy as np
    inverse=np.linalg.inv(gram)
    weights=inverse@targets
    projection=cross@inverse
    full=cross@weights
    for group in groups:
        correction=np.linalg.solve(inverse[np.ix_(group,group)],weights[group])
        yield full-projection[:,group]@correction


def audit(gallery,train,queries,claims,check):
    import numpy as np
    if (any(r["split"]!="train" for r in gallery) or len(queries)!=len(claims)
            or not np.isfinite(train).all() or not np.isfinite(queries).all()):
        raise ValueError("Invalid influence inputs")
    days=defaultdict(list)
    for i,row in enumerate(gallery):
        days[row["session"]].append(i)
    groups=list(days.values())
    classes=[n for n in NAMES if any(r["label"]==n for r in gallery)]
    targets=np.array([[float(r["label"]==n) for n in classes] for r in gallery])
    def distance(a,b):
        return np.maximum(0,(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T)
    dist=distance(train,train)
    scale=float(np.median(dist[np.triu_indices(len(train),1)]))
    if not scale>0:
        raise ValueError("Invalid kernel")
    gram=np.exp(-dist/scale)+CONFIG["ridge"]*np.eye(len(train))
    cross=np.exp(-distance(queries,train)/scale)
    full=cross@np.linalg.solve(gram,targets)
    removed=np.stack(list(deletions(gram,cross,targets,groups)))
    rows=[]
    for i,claim in enumerate(claims):
        if i%48==0:
            check()
        if not claim:
            rows.append(None)
            continue
        name,reference,margin=claim
        col=classes.index(name)
        rivals=[j for j in range(len(classes)) if j!=col]
        if (abs(full[i,col]-full[i,rivals].max()-margin)>1e-8
                or full[i,col]<CONFIG["minimum"] or margin<=CONFIG["margin"]):
            raise ValueError("Claim mismatch")
        scores=removed[:,i,col]
        leads=scores-removed[:,i,rivals].max(axis=1)
        fail=(scores<CONFIG["minimum"]) | (leads<=CONFIG["margin"])
        if not np.isfinite(leads).all():
            raise ValueError("Invalid deleted score")
        worst=int(np.argmin(np.minimum(scores-CONFIG["minimum"],leads-CONFIG["margin"])))
        rows.append(dict(name=name,reference=reference,score=float(full[i,col]),margin=margin,
                         failed=int(fail.sum()),switches=int((leads<0).sum()),tested=len(groups),
                         worst=[gallery[j]["id"] for j in groups[worst]],
                         without_score=float(scores[worst]),without_margin=float(leads[worst])))
    return rows


def run(path,validation,check):
    import numpy as np
    start=time.monotonic()
    folder=path.parent
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    manifest,screen=[json.loads((folder/n).read_text()) for n in ("manifest.json","similarity.json")]
    gallery,queries=partition(manifest,screen)
    base=checked(path)
    if (base["selection"]!=digest(gallery) or base["config"]!=CONFIG or base["omitted"] is not None
            or base["version"]!=manifest["dataset_version"]):
        raise ValueError("Mismatched training export")
    def verify():
        check()
        days=json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Changed reviews")
    verify()
    matrix=cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),base["feature_sha256"])
    if validation:
        rows,_=receipts(store,queries)
        vectors=np.stack([describe(raw)["combined"] for _,raw in read_crops(store,rows,check)])
        key,pred=predict(gallery,matrix,vectors,flags([s["provenance"] for s in rows]))
        models=dict(validation=key)
        groups=defaultdict(list)
        for i,r in enumerate(rows):
            groups[r["session"]].append(i)
        claims=[p["ridge"] for p in pred]
        for group in groups.values():
            keep=filter_claims([rows[i]["provenance"]["box"] for i in group],
                               [claims[i][0] if claims[i] else None for i in group])
            for i,value in zip(group,keep,strict=True):
                if not value:
                    claims[i]=None
        details=audit(gallery,matrix,vectors,claims,check)
    else:
        rows=[s|dict(canonical=s["id"]) for s in gallery]
        prior=base["results"]["none"]
        models=prior["models"]
        details=[None]*len(rows)
        for day in sorted(models):
            check()
            test=[i for i,s in enumerate(rows) if s["day"]==day]
            related={(k,rows[i][k]) for i in test for k in ("session","related_group")}
            fit=[i for i,s in enumerate(rows) if s["day"]!=day and
                 all((k,s[k]) not in related for k in ("session","related_group"))]
            result=audit([gallery[i] for i in fit],matrix[fit],matrix[test],
                         [prior["predictions"][i]["ridge"] for i in test],check)
            for i,r in zip(test,result,strict=True):
                details[i]=r
    output={}
    for key,field in (("original",None),("winner","switches"),("accepted","failed")):
        names=[r["name"] if r and (not field or not r[field]) else None for r in details]
        output[key]=measure(rows,names)
        print(key,output[key]["correct"],output[key]["wrong"])
    cases=[dict(id=s["id"],actual=s["label"],**d) for s,d in zip(rows,details,strict=True) if d]
    for r in cases:
        if r["actual"]=="Rowan" and r["name"]=="Nova":
            print({k:round(r[k],4) for k in ("score","margin","tested","failed","switches","without_score","without_margin")})
    verify()
    record=dict(source=digest(base),models=models,seed=None,validation=validation,cases=cases,results=output,
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    key=digest(record)
    save(folder/("influence-"+key[:16]+".json"),record|dict(checksum=key))
    print(key[:16],record["elapsed_s"])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--validation",action="store_true")
    args=parser.parse_args()
    with diagnostic(True) as check:
        run(args.report,args.validation,check)
