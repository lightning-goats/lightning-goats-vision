"""Learn a second decision from mistakes on other training days only."""
import argparse
from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import time

from coat_ridge import CONFIG, predict
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import NAMES, digest
from recurring_views import select, unchanged
from replay_inputs import cached_matrix
from reviewed_dataset import save, snapshot
from visibility_audit import flags


SETTINGS = dict(penalty=4.,iterations=12,thresholds=[.90,.98],
                inputs=["ridge_margin","closest","lead","daily","retrieval_agrees"])


def signals(row, similarity, gallery):
    if not row["ridge"]:
        return None
    name,_,margin = row["ridge"]
    own = max(float(x) for x,r in zip(similarity,gallery,strict=True) if r["label"]==name)
    rival = max(float(x) for x,r in zip(similarity,gallery,strict=True) if r["label"]!=name)
    return [margin,own,own-rival,int(bool(row["daily"])),int(bool(row["agreement"]))]


def fit(examples):
    import numpy as np
    if len({y for _,y in examples})!=2:
        raise ValueError("Need correct and incorrect claims")
    x = np.asarray([v for v,_ in examples],float)
    y = np.asarray([y for _,y in examples],float)
    if not np.isfinite(x).all() or x.shape[1]!=len(SETTINGS["inputs"]):
        raise ValueError("Bad calibration input")
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale<1.e-8] = 1.
    design = np.column_stack((np.ones(len(x)),(x-center)/scale))
    w = np.zeros(design.shape[1])
    penalty = np.eye(len(w))*SETTINGS["penalty"]
    penalty[0,0] = 0.
    for _ in range(SETTINGS["iterations"]):
        p = 1/(1+np.exp(-np.clip(design@w,-35,35)))
        grad = design.T@(p-y)+penalty@w
        hessian = design.T@((p*(1-p))[:,None]*design)+penalty
        w -= np.linalg.solve(hessian,grad)
    return dict(center=center.tolist(),scale=scale.tolist(),weights=w.tolist(),
                examples=len(x),errors=int(len(x)-y.sum()))


def confidence(model,v):
    from math import exp, isfinite
    if v is None:
        return None
    bias,*weights = model["weights"]
    z = bias+sum(w*(x-m)/s for x,m,s,w in zip(v,model["center"],model["scale"],weights,strict=True))
    if not isfinite(z):
        raise ValueError("Bad rejection score")
    return 1/(1+exp(-max(-35,min(35,z))))


def train(rows,vectors,marks,check):
    # The caller has already removed every outer query and related receipt.
    examples,models = [],{}
    for day in sorted({r["day"] for r in rows}):
        check()
        refs,queries = select(rows,day,None,"baseline")
        gallery = [rows[i] for i in refs]
        models[day],guesses = predict(gallery,vectors[refs],vectors[queries],[marks[i] for i in queries])
        sims = vectors[queries]@vectors[refs].T
        for i,p,s in zip(queries,guesses,sims,strict=True):
            v = signals(p,s,gallery)
            if v is not None:
                examples.append((v,int(p["ridge"][0]==rows[i]["label"])))
    return fit(examples) | dict(models=models)


def fold(rows,vectors,marks,day,check,baseline):
    refs,queries = select(rows,day,None,"baseline")
    gallery = [rows[i] for i in refs]
    model = train(gallery,vectors[refs],[marks[i] for i in refs],check)
    check()
    key,guesses = predict(gallery,vectors[refs],vectors[queries],[marks[i] for i in queries])
    if key!=baseline["models"][day] or digest(guesses)!=digest([baseline["predictions"][i] for i in queries]):
        raise ValueError("Ridge replay differs")
    result = {}
    for i,p,s in zip(queries,guesses,vectors[queries]@vectors[refs].T,strict=True):
        result[rows[i]["id"]] = confidence(model,signals(p,s,gallery))
    return model,result


def metrics(rows,guesses,scores):
    totals = {}
    for threshold in [0.]+SETTINGS["thresholds"]:
        counts = Counter()
        by_name = {name:Counter() for name in NAMES}
        failures = []
        for r,p in zip(rows,guesses,strict=True):
            value = scores[r["id"]]
            if (value is None)!=(p["ridge"] is None):
                raise ValueError("Changed prediction eligibility")
            name = p["ridge"][0] if value is not None and value>=threshold else None
            verdict = "held" if not name else "correct" if name==r["label"] else "wrong"
            counts[verdict]+=1
            if r["label"] in by_name:
                by_name[r["label"]][verdict]+=1
            if verdict=="wrong":
                by_name[name]["false_claims"]+=1
                failures.append(dict(id=r["id"],shown=name,actual=r["label"],score=value))
        totals[str(threshold)] = dict(counts=counts,by_name=by_name,failures=failures)
    return totals


def run(store,folder,check):
    start = time.monotonic()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest = load("manifest")
    rows,_ = partition(manifest,load("similarity"))
    base = load("recurring-baseline")
    prior = load("coat-ridge")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Reviews changed")
    verify()
    with store.connect() as db:
        geometry = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",
                                         (r["id"],)).fetchone()[0]) for r in rows]
    if (base.pop("checksum")!=digest(base) or base["stage"]!="baseline" or base["ridge"]!=CONFIG
            or base["metadata"]["selection"]!=digest(rows) or base["metadata"]["version"]!=manifest["dataset_version"]
            or digest(geometry)!=prior["geometry"] or prior["feature_sha256"]!=base["features"]):
        raise ValueError("Mismatched reference data")
    with (folder/"proposal-gallery.f64").open("rb") as source:
        vectors = cached_matrix(source.read(320*630*8+1),len(rows),base["features"])
    models,scores = {},{}
    marks = flags(geometry)
    for day in sorted({r["day"] for r in rows}):
        models[day],values = fold(rows,vectors,marks,day,check,base)
        scores.update(values)
    summary = metrics(rows,base["predictions"],scores)
    verify()
    report = dict(version=manifest["dataset_version"],source=digest(base),settings=SETTINGS,
                  models=models,scores=scores,summary=summary,seed=None,revision=subprocess.check_output(
                      ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  elapsed_s=time.monotonic()-start,timestamp=datetime.now(UTC).isoformat())
    save(folder/"identity-rejection.json",report | dict(checksum=digest(report)))
    print(report["elapsed_s"],{k:v["counts"] for k,v in summary.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.folder,check)
