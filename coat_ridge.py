"""Compare supervised coat scores and retrieval across training days only."""
import argparse
from collections import Counter
from datetime import datetime, UTC
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

from coat_probe import describe
from coat_validation import decide, partition, support_summary
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import NAMES, digest, fraction, score_predictions
from reviewed_dataset import save, snapshot
from visibility_audit import flags


CONFIG = dict(kernel="exp(-squared distance / median off-diagonal squared distance)",
              ridge=.1, minimum=.5, margin=.2, support=3)


def predict(gallery, train, queries, marks):
    """Fit one fold. Query labels and timestamps are deliberately absent."""
    import numpy as np
    if (not gallery or len(train)!=len(gallery) or len(queries)!=len(marks)
            or any(s["split"]!="train" for s in gallery)
            or not np.isfinite(train).all() or not np.isfinite(queries).all()):
        raise ValueError("Expected finite training gallery and matching inputs")
    names = [s["label"] for s in gallery]
    classes = [n for n in NAMES if n in names]
    if len(classes)<2:
        raise ValueError("Insufficient identities")
    targets = np.array([[float(name==n) for n in classes] for name in names])
    def distances(a,b):
        return np.maximum(0,(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T)
    dist = distances(train,train)
    scale = float(np.median(dist[np.triu_indices(len(train),1)]))
    if scale<=0:
        raise ValueError("Degenerate reference distances")
    gram = np.exp(-dist/scale)
    gram.flat[::len(train)+1] += CONFIG["ridge"]
    weights = np.linalg.solve(gram,targets)
    scores = np.exp(-distances(queries,train)/scale) @ weights
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite fit")
    model = digest(dict(classes=classes,training=[s["id"] for s in gallery],
                        features=sha256(train.tobytes()).hexdigest(),scale=scale,
                        weights=weights.tolist(),config=CONFIG))
    predictions = []
    for values,similarity,excluded in zip(scores,queries@train.T,marks,strict=True):
        winner, runner = np.argsort(-values,kind="stable")[:2]
        margin = float(values[winner]-values[runner])
        name = classes[winner]
        blocked = bool(excluded & {"shape","covered"})
        accepted = not blocked and values[winner]>=CONFIG["minimum"] and margin>CONFIG["margin"]
        near = decide(gallery,similarity,excluded)
        support = near and near["name"]==name
        best = max((i for i,n in enumerate(names) if n==name),key=lambda i:similarity[i])
        ridge = (name,gallery[best]["id"],margin)
        retrieval = (near["name"],near["reference_id"],near["margin"]) if near else None
        predictions.append(dict(retrieval=retrieval, ridge=ridge if accepted else None,
                                agreement=ridge if accepted and support else None))
    return model,predictions


def folds(samples, vectors, marks, check, omitted=None):
    if (not 1<=len(samples)<=256 or len(samples)!=len(vectors) or len(samples)!=len(marks)
            or any(s["split"]!="train" for s in samples)):
        raise ValueError("Training crops only")
    models, predictions = {},[None]*len(samples)
    for day in sorted({s["day"] for s in samples}):
        check()
        test = [i for i,s in enumerate(samples) if s["day"]==day]
        related = {(k,samples[i][k]) for i in test for k in ("session","related_group")}
        fit = [i for i,s in enumerate(samples) if s["day"]!=day and s["label"]!=omitted
               and not any((k,s[k]) in related for k in ("session","related_group"))]
        models[day],rows = predict([samples[i] for i in fit],vectors[fit],vectors[test],
                                   [marks[i] for i in test])
        for i,row in zip(test,rows,strict=True):
            predictions[i] = row
    return dict(models=models,predictions=predictions)


def evaluate(samples, vectors, marks, check):
    base = folds(samples,vectors,marks,check)
    reports = {}
    for method in ("retrieval","ridge","agreement"):
        decisions = {s["id"]:row[method] for s,row in zip(samples,base["predictions"],strict=True)}
        rows = [(s,d[0] if d else "Abstain",True) for s in samples for d in [decisions[s["id"]]]]
        rows.sort(key=lambda row: -decisions[row[0]["id"]][2]
                  if row[1] not in ("Abstain",row[0]["label"]) else 0)
        metrics = score_predictions(rows)
        choices = [dict(reference_id=decisions[s["id"]][1]) if decisions[s["id"]] else None
                   for s,_,_ in rows]
        metrics["evidence"] = support_summary(rows,choices,samples)
        for error in metrics["failures"]:
            choice = decisions[error["crop_id"]]
            if choice:
                error.update(reference_id=choice[1],margin=choice[2])
        for item in metrics["per_goat"].values():
            item["detection_recall"] = None
        metrics.update(split="training-day retrieval",synthetic=False,omitted_identity={},
                       evaluation_set=digest(sorted((s["id"],s["label"],s["day"]) for s in samples)),
                       model_sha256=digest([method,base["models"]]))
        reports[method] = metrics
    for name in NAMES:
        result = folds(samples,vectors,marks,check,name)
        for method,metrics in reports.items():
            pairs = [(s,row[method][0] if row[method] else "Abstain")
                     for s,row in zip(samples,result["predictions"],strict=True)]
            targets = [(s,g) for s,g in pairs if s["label"]==name]
            known = [(s,g) for s,g in pairs if s["label"] in NAMES and s["label"]!=name]
            votes = Counter(g for s,g in targets)
            correct = sum(s["label"]==g for s,g in known)
            metrics["omitted_identity"][name] = dict(
                support=len(targets),usable=len(targets),training_names=sorted(set(NAMES)-{name}),
                guesses=dict(votes),rejected=votes["Abstain"],rejection=fraction(votes["Abstain"],len(targets)),
                known_correct=correct,known_support=len(known),known_coverage=fraction(correct,len(known)),
                days=len({s["day"] for s,g in targets}),sessions=len({s["session"] for s,g in targets}),
                failures=[dict(crop_id=s["id"],shown=g) for s,g in targets if g!="Abstain"][:3])
    return base,reports


def run(store,folder,check):
    import numpy as np
    start = time.monotonic()
    manifest,audit,prior = [json.loads((folder/name).read_text()) for name in
                            ("manifest.json","similarity.json","coat-probe.json")]
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if snapshot(store,days,"America/Denver")!=manifest or prior["version"]!=manifest["dataset_version"]:
            raise ValueError("Changed reviews")
    verify()
    samples,_ = partition(manifest,audit)
    with store.connect() as db:
        records = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",(s["id"],)).fetchone()[0])
                   for s in samples]
    features = []
    for i,s in enumerate(samples):
        if i%16==0:
            check()
        raw = store.crops.image(s["id"])
        if not raw or sha256(raw).hexdigest()!=s["id"]:
            raise ValueError("Changed training crop")
        features.append(describe(raw)["combined"])
    vectors = np.stack(features)
    checksum = sha256(vectors.tobytes()).hexdigest()
    if checksum!=prior["scores"]["combined"]["feature_sha256"]:
        raise ValueError("Training descriptor mismatch")
    base,reports = evaluate(samples,vectors,flags(records),check)
    verify()
    stamp = datetime.now(UTC).isoformat()
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip()
    report = dict(version=manifest["dataset_version"],revision=revision,config=CONFIG,seed=None,
                  timestamp=stamp,elapsed_s=round(time.monotonic()-start,3),feature_sha256=checksum,
                  selection=digest(samples),geometry=digest(records),folds=base,reports=reports)
    entries = []
    for method,metrics in reports.items():
        key = "coat-ridge-"+digest([method,metrics,revision])[:18]
        correct = sum(v["correct"] for v in metrics["per_goat"].values())
        wrong = sum(v["named"] for v in metrics["per_goat"].values())-correct
        item = dict(id=key,title="Training days · coat model · "+method,recognition=metrics,
                    timestamp=stamp,revision=revision,status="Training diagnostic",
                    recipe="coat_ridge.py · leave one training date out · shape and overlap checks",
                    input=report["version"][:8]+" · training only",
                    result=f"{correct} correct, {wrong} wrong, {len(samples)-correct-wrong} abstained",
                    decision="No promotion. Reference is the nearest training crop for the claimed identity.",
                    next="Check unseen-goat rejection and per-goat coverage before validation.")
        entries.append((key,json.dumps(item,allow_nan=False)))
        print(key,method,item["result"])
    check()
    save(folder/"coat-ridge.json",report)
    with store.connect() as db:
        db.executemany("INSERT OR IGNORE INTO experiments VALUES (?,?)",entries)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config=json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.folder,check)
