"""Private validation of frozen cross-day retrieval. No public model or holdout access."""
import argparse
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

from coat_probe import describe
from dashboard import ROOT, Store
from fit_guard import FitGuard
from host_pressure import obs_running
from recognition import NAMES, digest, fraction, score_predictions, split_membership
from reviewed_dataset import FEATURE_VERSION, save, snapshot
from visibility_audit import flags
from vision_control import OverlayGate


def partition(manifest, audit):
    version = digest({k:v for k,v in manifest.items() if k!="dataset_version"})
    if (manifest["dataset_version"]!=version or manifest["embedding_revision"]!=FEATURE_VERSION
            or audit["dataset_version"]!=version or audit["final"] is not False or audit["counts"]["cross_split"]):
        raise ValueError("Need a screened non-final export")
    parts = split_membership(manifest)
    gallery = [s for s in parts["train"] if s["id"] not in audit["repeated_training"]]
    queries = parts["validation"]
    if (not queries or not set(NAMES).issubset(s["label"] for s in gallery)
            or len(gallery)+len(queries)>256):
        raise ValueError("Need all five identities and validation in a bounded export")
    return gallery, queries


def decide(gallery, scores, excluded, omitted=None):
    """Rank training references without consulting the query label."""
    if excluded & {"shape","covered"}:
        return None
    ranked = sorted(((float(value),s) for value,s in zip(scores,gallery,strict=True)
                     if s["label"]!=omitted), key=lambda pair:-pair[0])
    best, nearest = next(pair for pair in ranked if pair[1]["label"] in NAMES)
    name = nearest["label"]
    runner = next(v for v,s in ranked if s["label"] in NAMES and s["label"]!=name)
    contrary = next(v for v,s in ranked if s["label"]!=name)
    peers = [s for v,s in ranked if v>contrary and s["label"]==name]
    if best-runner<=.02 or len({s["session"] for s in peers})<3:
        return None
    return dict(name=name, days=len({s["day"] for s in peers}), margin=best-runner,
                reference_id=nearest["id"])


def support_summary(predictions, choices, gallery):
    """Count distinct recordings and sensitivity to repeated views without assuming independence."""
    reference_day = {s["id"]:s["day"] for s in gallery}
    by_id = {s["id"]:c for (s,_,_),c in zip(predictions,choices,strict=True)}
    def counts(rows):
        sessions = {s["session"] for s in rows}
        days = {s["day"] for s in rows}
        separated = None
        if all(s.get("captured_utc") for s in rows):
            stamps = [datetime.fromisoformat(s["captured_utc"]) for s in rows]
            if all(t.tzinfo is not None for t in stamps):
                last = None
                separated = 0
                for stamp in sorted(stamps):
                    if last is None or (stamp-last).total_seconds()>=3600:
                        separated += 1
                        last = stamp
        return dict(sessions=len(sessions),days=len(days),hour_spaced=separated)
    summary = {}
    for name in NAMES:
        targets = [s for s,_,_ in predictions if s["label"]==name]
        claims = [s for s,n,_ in predictions if n==name]
        nearest = Counter(by_id[s["id"]]["reference_id"] for s in claims)
        summary[name] = dict(targets=counts(targets),claims=counts(claims),
            nearest_examples=len(nearest),nearest_days=len({reference_day[k] for k in nearest}),
            most_reused=max(nearest.values(),default=0))
    return summary


def score(gallery, queries, similarities, geometry, check):
    reports = {}
    for omitted in (None,*NAMES):
        check()
        choices = [decide(gallery,values,marks,omitted) for values,marks in
                   zip(similarities,geometry,strict=True)]
        for days in (1,2):
            predictions = [(s,c["name"] if c and c["days"]>=days else "Abstain",True)
                           for s,c in zip(queries,choices,strict=True)]
            if omitted is None:
                evidence = support_summary(predictions,choices,gallery)
                refs = {s["id"]:c for s,c in zip(queries,choices) if c}
                predictions.sort(key=lambda p: -refs[p[0]["id"]]["margin"]
                                 if p[1] not in ("Abstain",p[0]["label"]) else 0)
                result = score_predictions(predictions)
                for case in result["failures"]:
                    if case["shown"]!="Abstain":
                        ref = refs[case["crop_id"]]
                        case.update(reference_id=ref["reference_id"],margin=ref["margin"])
                for row in result["per_goat"].values():
                    row["detection_recall"] = None
                result.update(split="validation", synthetic=False, omitted_identity={}, evidence=evidence,
                              evaluation_set=digest(sorted((s["id"],s["label"]) for s in queries)))
                reports[days] = result
            else:
                targets = [(s,n) for s,n,_ in predictions if s["label"]==omitted]
                known = [(s,n) for s,n,_ in predictions if s["label"] in NAMES and s["label"]!=omitted]
                guesses = Counter(n for s,n in targets)
                correct = sum(s["label"]==n for s,n in known)
                reports[days]["omitted_identity"][omitted] = dict(
                    support=len(targets),usable=len(targets),skipped=None if targets else "No validation support",
                    training_names=sorted(set(NAMES)-{omitted}),guesses=dict(guesses),
                    days=len({s["day"] for s,n in targets}),sessions=len({s["session"] for s,n in targets}),
                    rejected=guesses["Abstain"],rejection=fraction(guesses["Abstain"],len(targets)),
                    known_correct=correct,known_support=len(known),known_coverage=fraction(correct,len(known)),
                    failures=[dict(crop_id=s["id"],shown=n) for s,n in targets if n!="Abstain"][:3])
    return reports


def run(store, folder, check):
    start = time.monotonic()
    days = json.loads((store.path.parent/"recording-days.json").read_text())
    manifest, audit, probe = [json.loads((folder/file).read_text()) for file in
                              ("manifest.json","similarity.json","coat-probe.json")]
    def verify():
        check()
        if snapshot(store,days,"America/Denver")!=manifest or manifest["dataset_version"]!=probe["version"]:
            raise ValueError("Changed reviews")
    verify()
    gallery,queries = partition(manifest,audit)
    import numpy as np
    vectors = []
    for i,s in enumerate(gallery+queries):
        if i%16==0:
            check()
        raw = store.crops.image(s["id"])
        if not raw or sha256(raw).hexdigest()!=s["id"]:
            raise ValueError("Changed crop")
        vectors.append(describe(raw)["combined"])
    train = np.stack(vectors[:len(gallery)])
    if sha256(train.tobytes()).hexdigest()!=probe["scores"]["combined"]["feature_sha256"]:
        raise ValueError("Training descriptor mismatch")
    with store.connect() as db:
        records = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",(s["id"],)).fetchone()[0])
                   for s in queries]
    similarities = np.stack(vectors[len(gallery):]) @ train.T
    if not np.isfinite(similarities).all():
        raise ValueError("Nonfinite similarities")
    results = score(gallery,queries,similarities,flags(records),check)
    verify()
    stamp = datetime.now(UTC).isoformat()
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    entries = []
    for minimum,metrics in results.items():
        model = digest([revision,minimum,train.tolist(),gallery])
        key = "coat-validation-"+digest([model,metrics])[:18]
        metrics["model_sha256"] = model
        correct = sum(r["correct"] for r in metrics["per_goat"].values())
        wrong = sum(r["named"] for r in metrics["per_goat"].values())-correct
        record = dict(id=key,title=f"Validation · coat retrieval · {minimum} supporting date"+
                      ("s" if minimum==2 else ""),status="Private diagnostic",timestamp=stamp,
                      revision=revision,recipe="Guarded coat_validation.py with the screened training gallery",
                      input=manifest["dataset_version"][:8]+" · reviewed query boxes",
                      result=f"{correct} correct, {wrong} wrong, {len(queries)-correct-wrong} abstained",
                      decision="No public promotion. Geometry uses reviewed crops.",
                      next="Inspect errors and support by goat.",recognition=metrics)
        entries.append((key,json.dumps(record,allow_nan=False)))
        print(key,record["result"])
    check()
    save(folder/"coat-validation.json",dict(version=manifest["dataset_version"],revision=revision,
        timestamp=stamp,elapsed_s=round(time.monotonic()-start,3),geometry=digest(records),results=results))
    with store.connect() as db:
        db.executemany("INSERT OR IGNORE INTO experiments VALUES (?,?)",entries)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    gate = OverlayGate()
    guard = FitGuard() if args.guarded else None
    def checkpoint():
        if not gate.allows_output():
            raise SystemExit("Vision disabled")
        reason = guard.reason() if guard else ("OBS open" if obs_running() else None)
        if reason:
            raise SystemExit(reason)
    checkpoint()
    config=json.loads((ROOT/"config.json").read_text())
    run(Store(ROOT/config["database"],config),args.folder,checkpoint)
