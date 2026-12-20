"""Replay a missed detection on the entire reviewed validation proposal set."""
import argparse
from collections import defaultdict
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import time

from arrival_identity import METHODS
from coat_probe import describe
from coat_ridge import CONFIG, predict
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from proposal_identity import filter_claims, measure, receipts, score_boxes
from recognition import NAMES, digest
from recurring_views import unchanged
from replay_inputs import cached_matrix, check_budget, read_crops
from reviewed_dataset import save, snapshot
from visibility_audit import flags


def claims(rows,predictions,method):
    geometry = flags([r["provenance"] for r in rows])
    return [p[method][0] if p[method] and not marks & {"shape","covered"} else None
            for p,marks in zip(predictions,geometry,strict=True)]


def score(rows,predictions,method,*,allow=None):
    sessions = defaultdict(list)
    for i,r in enumerate(rows):
        if r["split"]!="validation":
            raise ValueError("Validation only")
        sessions[r["session"]].append(i)
    def show(indices):
        subset = [rows[i] for i in indices]
        names = claims(subset,[predictions[i] for i in indices],method)
        filtered = filter_claims([r["provenance"]["box"] for r in subset],names)
        # Preserve the conflict veto even when one claimant fails the extra check.
        if allow is None:
            return filtered
        return [n if allow[i] else None for i,n in zip(indices,filtered,strict=True)]
    shown = [None]*len(rows)
    missing = []
    for indices in sessions.values():
        for i,label in zip(indices,show(indices),strict=True):
            shown[i] = label
        targets = {rows[i]["canonical"]:rows[i]["label"] for i in indices if rows[i]["label"] in NAMES}
        for key,target in targets.items():
            rest = [i for i in indices if rows[i]["canonical"]!=key]
            if any(rows[i]["label"]==target for i in rest):
                raise ValueError("Unresolved duplicate target")
            after = show(rest) if rest else []
            missing.append(dict(target=key,name=target,remaining=len(rest),
                false=[rows[i]["id"] for i,v in zip(rest,after,strict=True) if v==target],
                changes=[dict(id=rows[i]["id"],actual=rows[i]["label"],before=shown[i],after=v)
                         for i,v in zip(rest,after,strict=True) if shown[i]!=v]))
    return dict(guarded=measure(rows,shown),decisions=shown,missing=missing)


def run(folder,store,check,*,reject=False):
    import numpy as np
    start = time.monotonic()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest = load("manifest")
    gallery,queries = partition(manifest,load("similarity"))
    prior = load("proposal-identity")
    ridge = load("coat-ridge-validation")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Reviews changed")
        rows,reports = receipts(store,queries)
        check_budget(len(gallery),len(rows))
        if (prior["selection"]!=digest([gallery,rows,reports]) or ridge["selection"]!=digest(queries)
                or ridge["config"]!=CONFIG or ridge["feature_sha256"]!=prior["gallery_sha256"]
                or not prior["version"]==ridge["version"]==manifest["dataset_version"]):
            raise ValueError("Changed proposal inputs")
        return rows
    rows = verify()
    with (folder/"proposal-gallery.f64").open("rb") as source:
        train = cached_matrix(source.read(320*630*8+1),len(gallery),prior["gallery_sha256"])
    vectors = np.stack([describe(raw)["combined"] for _,raw in read_crops(store,rows,check)])
    check()
    model,raw = predict(gallery,train,vectors,[set() for _ in rows])
    if model!=ridge["folds"]["models"]["training"]:
        raise ValueError("Changed fit")
    lookup = {r["id"]:i for i,r in enumerate(rows)}
    retained = [lookup[q["id"]] for q in queries]
    _,_,_,_,expected = score_boxes(gallery,rows,vectors@train.T)
    if measure(rows,expected)!=prior["guarded"]:
        raise ValueError("Changed original retrieval replay")
    results = {}
    for method in METHODS:
        check()
        names = claims([rows[i] for i in retained],[raw[i] for i in retained],method)
        original = [p[method][0] if p[method] else None for p in ridge["folds"]["predictions"]]
        if names!=original:
            raise ValueError("Changed retained predictions")
        results[method] = score(rows,raw,method)
    extra = {}
    if reject:
        from identity_rejection import SETTINGS, confidence, signals, train as fit_rejection
        baseline = load("missing-validation")
        nested = load("identity-rejection")
        training = load("recurring-baseline")
        if (baseline.pop("checksum")!=digest(baseline) or baseline["results"]!=results
                or nested.pop("checksum")!=digest(nested) or nested["settings"]!=SETTINGS
                or training.pop("checksum")!=digest(training) or nested["source"]!=digest(training)
                or training["metadata"]["selection"]!=digest(gallery)
                or nested["version"]!=manifest["dataset_version"]):
            raise ValueError("Mismatched rejection baseline")
        with store.connect() as db:
            geometry = [json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",
                                             (r["id"],)).fetchone()[0]) for r in gallery]
        if digest(geometry)!=load("coat-ridge")["geometry"]:
            raise ValueError("Training geometry changed")
        fitted = fit_rejection(gallery,train,flags(geometry),check)
        if fitted["models"]!=training["models"]:
            raise ValueError("Changed training folds")
        values = [confidence(fitted,signals(p,s,gallery))
                  for p,s in zip(raw,vectors@train.T,strict=True)]
        for threshold in SETTINGS["thresholds"]:
            allow = [v is not None and v>=threshold for v in values]
            results[str(threshold)] = score(rows,raw,"ridge",allow=allow)
        extra = dict(rejection=fitted,settings=SETTINGS,seed=None,values=values,
                     training_report=digest(nested),baseline=digest(baseline))
    verify()
    report = dict(version=manifest["dataset_version"],model=model,source=digest(prior),
                  reference=digest(ridge),results=results,revision=subprocess.check_output(
                      ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  elapsed_s=time.monotonic()-start,timestamp=datetime.now(UTC).isoformat(),**extra)
    save(folder/("rejection-validation.json" if reject else "missing-validation.json"),report | dict(checksum=digest(report)))
    print(report["elapsed_s"])
    for method,r in results.items():
        print(method,r["guarded"]["correct"],r["guarded"]["wrong"],
              sum(bool(m["remaining"]) for m in r["missing"]),
              sum(len(m["false"]) for m in r["missing"]),
              sum(len(m["changes"]) for m in r["missing"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--guarded",action="store_true")
    parser.add_argument("--reject",action="store_true")
    args = parser.parse_args()
    with diagnostic(args.guarded) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(args.folder,Store(ROOT/config["database"],config),check,reject=args.reject)
