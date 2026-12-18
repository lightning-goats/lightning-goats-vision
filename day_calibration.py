"""Training-day diagnostics for the existing centroid model. Never selects a model."""

import argparse
from collections import Counter
import json
from math import fsum
from pathlib import Path
import subprocess
import time

from fit_guard import FitGuard
from host_pressure import obs_running
from recognition import NAMES, digest, normalize, split_membership, train
from reviewed_dataset import FEATURE_VERSION, save
from vision_control import OverlayGate

MARGINS = (.10, .075, .05, .035, .025, .015, .01, .005, 0.)


def diagnostic_margin(results, support):
    """Prefer more correct calls with no errors. Otherwise expose the coverage trade-off."""
    baseline = results[0]
    clean = [r for r in results if r["wrong"] == 0 and r["correct"] > baseline["correct"]]
    if clean:
        return max(clean, key=lambda r:(r["correct"],r["margin"]))["margin"]

    def score(row):
        terms = []
        for name in NAMES:
            item = row["by_name"][name]
            tp = item["correct"]
            terms.append(2*tp / (support[name]+tp+item["false_claims"]))
        return sum(terms)/len(terms), row["margin"]

    return max(results[1:], key=score)["margin"]


def screen(manifest, embeddings, audit, check):
    version = digest({k:v for k,v in manifest.items() if k != "dataset_version"})
    if (manifest["dataset_version"] != version or manifest["embedding_revision"] != FEATURE_VERSION
            or audit["dataset_version"] != version or audit["final"] is not False
            or audit["counts"]["cross_split"] or audit["embedding_digest"] != digest(embeddings)):
        raise ValueError("Expected a matching screened non-final export")
    members = split_membership(manifest)["train"]
    if len(members) > 256:
        raise ValueError("Training set too large for this diagnostic")
    rows = [(s,normalize(embeddings[s["id"]])) for s in members if embeddings[s["id"]] is not None]
    days = sorted({s["day"] for s,v in rows})
    if not 2 <= len(days) <= 14:
        raise ValueError("Need two to fourteen training days")
    scores = []
    folds = {}
    for day in days:
        check()
        model = train([(s,v) for s,v in rows if s["day"] != day])
        if set(model) != set(NAMES):
            raise ValueError("Every fold needs all five training identities")
        test = [(s,v) for s,v in rows if s["day"] == day]
        folds[day] = dict(samples=len(test), model_sha256=digest(model))
        for index,(s,v) in enumerate(test):
            if index % 32 == 0:
                check()
            ranked = sorted((fsum(a*b for a,b in zip(v,w,strict=True)),name)
                            for name,w in model.items())
            best, name = ranked[-1]
            scores.append((s["label"],name,best,best-ranked[-2][0]))
    results = []
    support = Counter(s[0] for s in scores)
    for margin in MARGINS:
        claims = [(truth,name) for truth,name,score,gap in scores if score >= .90 and gap >= margin]
        correct = Counter(name for truth,name in claims if truth == name)
        wrong = Counter(name for truth,name in claims if truth != name)
        results.append(dict(margin=margin, correct=sum(correct.values()), wrong=sum(wrong.values()),
                            rejected=len(scores)-len(claims), by_name={
                                name:dict(correct=correct[name],false_claims=wrong[name]) for name in NAMES}))
    check()
    return dict(version=version, minimum_similarity=.90, support=dict(support), folds=folds,
                diagnostic_margin=diagnostic_margin(results, support), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--guarded", action="store_true")
    args = parser.parse_args()
    gate = OverlayGate()
    guard = FitGuard() if args.guarded else None
    def check():
        if not gate.allows_output():
            raise SystemExit("Vision disabled")
        reason = guard.reason() if guard else ("OBS open" if obs_running() else None)
        if reason:
            raise SystemExit(reason)

    check()
    start = time.monotonic()
    inputs = [json.loads((args.folder/name).read_text()) for name in
              ("manifest.json", "embeddings.json", "similarity.json")]
    report = screen(*inputs, check)
    report.update(revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  elapsed_s=round(time.monotonic()-start,3))
    save(args.folder/"day-calibration.json",report)
    print(report["support"], report["elapsed_s"], report["diagnostic_margin"])
    for row in report["results"]:
        print(row["margin"],row["correct"],row["wrong"],row["rejected"])


if __name__ == "__main__":
    main()
