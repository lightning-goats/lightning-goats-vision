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
from replay_inputs import cached_matrix, check_budget, read_crops
from visibility_audit import flags


CONFIG = dict(kernel="exp(-squared distance / median off-diagonal squared distance)",
              ridge=.1, minimum=.5, margin=.2, support=3, independent_days=2)


def day_support(gallery, similarity, name):
    """Require the same unique global winner and independent daily wins."""
    by_day = {}
    for row,value in zip(gallery,similarity,strict=True):
        scores = by_day.setdefault(row["day"],[float("-inf"),float("-inf")])
        side = int(row["label"]!=name)
        scores[side] = max(scores[side],float(value))
    # A day with no competitor is not evidence for discrimination.
    return (max(a for a,b in by_day.values()) > max(b for a,b in by_day.values())
            and sum(a>b>float("-inf") for a,b in by_day.values())>=CONFIG["independent_days"])


def rank_audit(gallery, vectors, check):
    """Explain the first retrieval failure for each named query, before geometry."""
    if len(gallery)!=len(vectors) or any(s["split"]!="train" for s in gallery):
        raise ValueError("Expected training gallery")
    totals = {n:dict(stage=Counter(),closer=Counter()) for n in NAMES}
    for i,(query,values) in enumerate(zip(gallery,vectors@vectors.T,strict=True)):
        if i%24==0:
            check()
        name = query["label"]
        if name not in NAMES:
            continue
        candidates = [(float(v),r) for v,r in zip(values,gallery,strict=True)
                      if all(query[k]!=r[k] for k in ("day","session","related_group"))]
        own = [(v,r) for v,r in candidates if r["label"]==name]
        other = [(v,r) for v,r in candidates if r["label"]!=name]
        if not own or not other:
            totals[name]["stage"]["missing"]+=1
            continue
        contrary, rival = max(other,key=lambda pair:pair[0])
        lead = max(v for v,r in own)-contrary
        peers = [r for v,r in own if v>contrary]
        if lead<=0:
            stage = "outranked" if lead<0 else "tie"
            totals[name]["closer"][rival["label"]]+=1
        elif lead<=.02:
            stage = "margin"
        elif len({r["session"] for r in peers})<CONFIG["support"]:
            stage = "receipts"
        elif len({r["day"] for r in peers})<CONFIG["independent_days"]:
            stage = "days"
        else:
            stage = "pass"
        totals[name]["stage"][stage]+=1
    return totals


def sample_weights(gallery, balance):
    """Keep total named mass fixed. Each negative retains one unit."""
    if balance not in ("none","goat","goat-day") or any(r["split"]!="train" for r in gallery):
        raise ValueError("Invalid training balance")
    if balance=="none":
        return [1.]*len(gallery)
    counts = Counter(r["label"] for r in gallery if r["label"] in NAMES)
    if not counts:
        raise ValueError("No named examples")
    target = sum(counts.values())/len(counts)
    daily = Counter((r["label"],r["day"]) for r in gallery)
    days = Counter(n for n,_ in daily)
    result = []
    for row in gallery:
        n = row["label"]
        if n not in counts:
            result.append(1.)
        elif balance=="goat":
            result.append(target/counts[n])
        else:
            result.append(target/(days[n]*daily[n,row["day"]]))
    return result


def prepare(gallery, train, *, balance="none"):
    """Fit once for repeated private queries. Snapshot all references in memory."""
    import numpy as np
    gallery = [dict(r) for r in gallery]
    train = train.copy()
    if (not gallery or len(train)!=len(gallery)
            or any(s["split"]!="train" for s in gallery)
            or not np.isfinite(train).all()):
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
    if balance=="none":
        gram.flat[::len(train)+1] += CONFIG["ridge"]
    else:
        gram.flat[::len(train)+1] += CONFIG["ridge"]/np.array(sample_weights(gallery,balance))
    weights = np.linalg.solve(gram,targets)
    model = digest(dict(classes=classes,training=[s["id"] for s in gallery],
                        features=sha256(train.tobytes()).hexdigest(),scale=scale,
                        weights=weights.tolist(),config=CONFIG))
    if balance!="none":
        model = digest([model,balance,sample_weights(gallery,balance)])

    def classify(queries, marks):
        if len(queries)!=len(marks) or not np.isfinite(queries).all():
            raise ValueError("Expected finite queries and matching inputs")
        scores = np.exp(-distances(queries,train)/scale) @ weights
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite fit")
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
                                    agreement=ridge if accepted and support else None,
                                    daily=ridge if accepted and day_support(gallery,similarity,name) else None))
        return predictions


    return model,classify


def predict(gallery, train, queries, marks, *, balance="none"):
    model,classify = prepare(gallery,train,balance=balance)
    return model,classify(queries,marks)


def folds(samples, vectors, marks, check, omitted=None, *, balance="none"):
    if (not 1<=len(samples)<=320 or len(samples)!=len(vectors) or len(samples)!=len(marks)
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
                                   [marks[i] for i in test],balance=balance)
        for i,row in zip(test,rows,strict=True):
            predictions[i] = row
    return dict(models=models,predictions=predictions)


def evaluate(samples, vectors, marks, check):
    return summarize(samples,samples,lambda omitted:folds(samples,vectors,marks,check,omitted))


def validate(gallery,train,queries,vectors,marks,check):
    check_budget(len(gallery),len(queries))
    if (not gallery or not queries or len(queries)!=len(vectors)
            or len(gallery)!=len(train) or any(s["split"]!="train" for s in gallery)
            or any(s["split"]!="validation" for s in queries)):
        raise ValueError("Separate training and validation crops required")
    for key in ("id","session","day","related_group"):
        if {s[key] for s in gallery} & {s[key] for s in queries}:
            raise ValueError("Overlapping split")
    def run_one(omitted):
        check()
        fit = [i for i,s in enumerate(gallery) if s["label"]!=omitted]
        model,rows = predict([gallery[i] for i in fit],train[fit],vectors,marks)
        return dict(models={"training":model},predictions=rows)
    return summarize(queries,gallery,run_one,validation=True)


def summarize(samples,gallery,run_one,*,validation=False,omissions=NAMES):
    base = run_one(None)
    tag = "validation" if validation else "training-day retrieval"
    keys = ("id","label") if validation else ("id","label","day")
    evaluation = digest(sorted(tuple(s[k] for k in keys) for s in samples))
    reports = {}
    for method in ("retrieval","ridge","agreement","daily"):
        decisions = {s["id"]:row[method] for s,row in zip(samples,base["predictions"],strict=True)}
        rows = [(s,d[0] if d else "Abstain",True) for s in samples for d in [decisions[s["id"]]]]
        rows.sort(key=lambda row: -decisions[row[0]["id"]][2]
                  if row[1] not in ("Abstain",row[0]["label"]) else 0)
        metrics = score_predictions(rows)
        choices = [dict(reference_id=decisions[s["id"]][1]) if decisions[s["id"]] else None
                   for s,_,_ in rows]
        metrics["evidence"] = support_summary(rows,choices,gallery)
        for error in metrics["failures"]:
            choice = decisions[error["crop_id"]]
            if choice:
                error.update(reference_id=choice[1],margin=choice[2])
        for item in metrics["per_goat"].values():
            item["detection_recall"] = None
        metrics.update(split=tag,synthetic=False,omitted_identity={},
                       evaluation_set=evaluation,
                       model_sha256=digest([method,base["models"]]))
        reports[method] = metrics
    for name in omissions:
        result = run_one(name)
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


STAGES = ("base",*NAMES)


def staged(samples,vectors,marks,check,folder,metadata,stage,verify):
    """One trial per guarded unit. Never publish a partial comparison."""
    def part(name):
        return folder/("ridge-trial-"+name+".json")
    if stage in STAGES:
        start = time.monotonic()
        result = folds(samples,vectors,marks,check,None if stage=="base" else stage)
        verify()
        record = dict(metadata=metadata,stage=stage,result=result,
                      elapsed_s=round(time.monotonic()-start,3))
        save(part(stage),record|dict(checksum=digest(record)))
        return None
    if stage!="summarize":
        raise ValueError("Invalid training stage")
    def one(name):
        check()
        key = name or "base"
        saved = json.loads(part(key).read_text())
        if (saved.pop("checksum")!=digest(saved) or saved["metadata"]!=metadata
                or saved["stage"]!=key):
            raise ValueError("Changed training inputs or partial results")
        return saved["result"]
    return summarize(samples,samples,one)


def run(store,folder,check,*,validation=False,cached=False,stage=None):
    import numpy as np
    if stage and validation:
        raise ValueError("Staging is only for training folds")
    start = time.monotonic()
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip()
    manifest,audit,prior = [json.loads((folder/name).read_text()) for name in
                            ("manifest.json","similarity.json","coat-probe.json")]
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if snapshot(store,days,"America/Denver")!=manifest or prior["version"]!=manifest["dataset_version"]:
            raise ValueError("Changed reviews")
    verify()
    gallery,queries = partition(manifest,audit)
    samples = queries if validation else gallery
    if validation:
        prior_fit = json.loads((folder/"coat-ridge.json").read_text())
        if (prior_fit["selection"]!=digest(gallery) or prior_fit["config"]!=CONFIG
                or prior_fit["version"]!=manifest["dataset_version"]):
            raise ValueError("Run training folds first")
    with store.connect() as db:
        records = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",(s["id"],)).fetchone()[0])
                   for s in samples]
    expected = prior["scores"]["combined"]["feature_sha256"]
    if cached:
        with (folder/"proposal-gallery.f64").open("rb") as source:
            train = cached_matrix(source.read(320*630*8+1),len(gallery),expected)
    else:
        train = np.stack([describe(raw)["combined"] for _,raw in read_crops(store,gallery,check)])
    checksum = sha256(train.tobytes()).hexdigest()
    if checksum!=expected:
        raise ValueError("Training descriptor mismatch")
    if validation:
        if prior_fit["feature_sha256"]!=checksum:
            raise ValueError("Training run descriptor mismatch")
        vectors = np.stack([describe(raw)["combined"] for _,raw in read_crops(store,queries,check)])
        base,reports = validate(gallery,train,queries,vectors,flags(records),check)
    else:
        if stage:
            metadata = dict(revision=revision,version=manifest["dataset_version"],config=CONFIG,
                            selection=digest(gallery),geometry=digest(records),feature_sha256=checksum)
            result = staged(samples,train,flags(records),check,folder,
                            metadata,stage,verify)
            if result is None:
                print("Saved training trial",stage)
                return
            base,reports = result
        else:
            base,reports = evaluate(samples,train,flags(records),check)
        base["ranking"] = rank_audit(gallery,train,check)
    verify()
    stamp = datetime.now(UTC).isoformat()
    report = dict(version=manifest["dataset_version"],revision=revision,config=CONFIG,seed=None,cached=cached,stage=stage,
                  timestamp=stamp,elapsed_s=round(time.monotonic()-start,3),feature_sha256=checksum,
                  selection=digest(samples),geometry=digest(records),folds=base,reports=reports)
    title = "Validation" if validation else "Training days"
    scope = "validation replay" if validation else "training only"
    entries = []
    for method,metrics in reports.items():
        key = "coat-ridge-"+digest([method,metrics,revision])[:18]
        correct = sum(v["correct"] for v in metrics["per_goat"].values())
        wrong = sum(v["named"] for v in metrics["per_goat"].values())-correct
        item = dict(id=key,title=title+" · coat model · "+method,recognition=metrics,
                    timestamp=stamp,revision=revision,status=title+" diagnostic",
                    recipe="coat_ridge.py · "+scope+" · shape and overlap checks",
                    input=report["version"][:8]+" · "+scope,
                    result=f"{correct} correct, {wrong} wrong, {len(samples)-correct-wrong} abstained",
                    decision="No promotion. Reference is the nearest training crop for the claimed identity.",
                    next="Inspect unseen-goat rejection and per-goat coverage.")
        entries.append((key,json.dumps(item,allow_nan=False)))
        print(key,method,item["result"])
    check()
    save(folder/("coat-ridge-validation.json" if validation else "coat-ridge.json"),report)
    with store.connect() as db:
        db.executemany("INSERT OR IGNORE INTO experiments VALUES (?,?)",entries)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    parser.add_argument("--validation",action="store_true")
    parser.add_argument("--cached-gallery",action="store_true")
    parser.add_argument("--stage",choices=(*STAGES,"summarize"))
    args = parser.parse_args(argv)
    with diagnostic(args.guarded) as check:
        config=json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.folder,check,validation=args.validation,
            cached=args.cached_gallery,stage=args.stage)


if __name__=="__main__":
    main()
