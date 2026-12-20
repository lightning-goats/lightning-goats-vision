"""Explain a change in the Rowan minus Nova ridge score between two validation crops."""
from datetime import UTC,datetime
import json
from math import comb
from pathlib import Path
import subprocess
import time

from coat_probe import describe
from coat_ridge import CONFIG,predict
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from prospective_review import panel
from recognition import NAMES,digest
from recurring_views import unchanged
from replay_inputs import cached_matrix, read_crops
from reviewed_dataset import save,snapshot

GROUPS=("upper color","middle color","lower color",
        "upper texture 1","lower texture 1","upper texture 3","lower texture 3",
        "upper texture 6","lower texture 6")


def differences(values):
    """Exact average marginal effect over all block replacement orders."""
    n=(len(values)-1).bit_length()
    if not 1<=n<=9 or len(values)!=2**n:
        raise ValueError("Expected all subsets")
    effects=[]
    for i in range(n):
        bit=1<<i
        effects.append(sum((values[s+bit]-values[s])/(n*comb(n-1,s.bit_count()))
                           for s in range(len(values)) if not s&bit))
    if not abs(sum(effects)-(values[-1]-values[0]))<1e-8:
        raise ValueError("Unaccounted score change")
    return list(map(float,effects))


def contrast(gallery,train,pair,check):
    import numpy as np
    if (any(r["split"]!="train" for r in gallery) or train.shape!=(len(gallery),630)
            or pair.shape!=(2,630) or not np.isfinite(pair).all() or not np.isfinite(train).all()):
        raise ValueError("Expected the combined descriptor")
    targets=np.array([[float(r["label"]==n) for n in NAMES] for r in gallery])
    norm=(train*train).sum(1)
    dist=np.maximum(0,norm[:,None]+norm[None,:]-2*train@train.T)
    scale=float(np.median(dist[np.triu_indices(len(train),1)]))
    if not scale>0:
        raise ValueError("Degenerate scale")
    check()
    weights=np.linalg.solve(np.exp(-dist/scale)+CONFIG["ridge"]*np.eye(len(train)),targets)
    # Each block has fixed norm. The squared distances are additive by block.
    pieces=np.split(pair[:,None,:]-train[None,:,:],[48,96,144,225,306,387,468,549],axis=2)
    a,b=np.stack([(p*p).sum(2) for p in pieces],axis=1)
    masks=(np.arange(512)[:,None]>>np.arange(9))&1
    scores=np.exp(-(a.sum(0)+masks@(b-a))/scale)@weights
    ends=scores[[0,-1]]
    for row,name in zip(ends,("Nova","Rowan"),strict=True):
        top=np.argsort(-row,kind="stable")
        if (NAMES[top[0]]!=name or row[top[0]]<CONFIG["minimum"]
                or row[top[0]]-row[top[1]]<=CONFIG["margin"]):
            raise ValueError("Different winning identity")
    change=scores[:,NAMES.index("Rowan")]-scores[:,NAMES.index("Nova")]
    return dict(scores=[dict(zip(NAMES,row.tolist())) for row in ends],
                contributions=dict(zip(GROUPS,differences(change),strict=True)))


def run(store,path,check):
    import numpy as np
    start=time.monotonic()
    folder=path.parent
    trial=json.loads(path.read_text())
    if path.name!="prospective-"+digest(trial)[:16]+".json":
        raise ValueError("Changed trial")
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest=load("manifest")
    gallery,queries=partition(manifest,load("similarity"))
    prior=load("coat-probe")
    if trial["dataset"]!=manifest["dataset_version"] or prior["version"]!=trial["dataset"]:
        raise ValueError("Wrong export")
    def verify():
        check()
        days=json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Changed reviews")
    verify()
    rows=panel(gallery,queries,trial)
    selected=[]
    for claim in ("Nova","Rowan"):
        target,=[q for q,r in zip(queries,rows,strict=True)
                 if q["label"]=="Rowan" and r["ridge"]["base"]==claim]
        selected.append(target)
    train=cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),
                        prior["scores"]["combined"]["feature_sha256"])
    pair=np.stack([describe(raw)["combined"] for _,raw in read_crops(store,selected,check)])
    model,_=predict(gallery,train,pair,[set(),set()])
    if model!=trial["results"]["base"]["model"]:
        raise ValueError("Changed model")
    result=contrast(gallery,train,pair,check)
    verify()
    result.update(model=model,source=digest(trial),selection=digest(selected),elapsed_s=time.monotonic()-start,
                  timestamp=datetime.now(UTC).isoformat(),revision=subprocess.check_output(
                      ["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip())
    save(folder/("contrast-"+digest(result)[:16]+".json"),result)
    print(digest(result)[:16],result)


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        config=json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),Path(sys.argv[1]),check)
