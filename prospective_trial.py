"""Fit isolated identity candidates using pending, hidden training votes only."""
from datetime import datetime, UTC
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from assisted_trial import score, totals
from coat_probe import describe
from coat_ridge import CONFIG, predict
from coat_validation import partition
from crop_queue import assignments, recording_role, review_fields, review_groups
from crop_similarity import SimilarityAudit, signature
from dashboard import ROOT, Store
from fit_guard import diagnostic
from masked_review import CHOICES
from recognition import NAMES, digest
from recurring_views import unchanged
from replay_inputs import cached_matrix, check_budget, read_crops
from reviewed_dataset import save, snapshot
from visibility_audit import flags


def pending(store, days):
    with store.connect() as db:
        db.execute("BEGIN")
        roles = assignments(db)
        items = [review_fields(r) for r in db.execute("SELECT id,label,revision,provenance FROM crops")]
        conflicts, duplicates = review_groups(items, NAMES, db, [])
        excluded = set(duplicates).union(k for g in conflicts for k in g["ids"])
        votes = {r["crop_id"]:r for r in db.execute("""
            SELECT * FROM masked_votes WHERE expired=0 AND name IS NOT NULL
            AND NOT EXISTS (SELECT 1 FROM visual_suggestions s WHERE s.crop_id=masked_votes.crop_id)
            AND NOT EXISTS (SELECT 1 FROM crop_events e WHERE e.crop_id=masked_votes.crop_id)""")}
        result = []
        for item in items:
            key = item["id"]
            if key not in votes or key in excluded or item["revision"] or item["label"] is not None:
                continue
            vote = votes[key]
            day = vote["day"]
            if (days.get(day)!="train" or recording_role(item,roles)!=("train",day)
                    or vote["name"] not in CHOICES):
                raise ValueError("Invalid training vote")
            meta = item["provenance"]
            result.append(dict(id=key, day=day, session=meta["session"], split="train",
                               label=vote["name"], batch=vote["batch"],
                               related_group=meta.get("related_group",digest([meta["session"],meta["track"]]))))
        return sorted(result,key=lambda r:r["id"])


def screen(store, gallery, queries, extra, check):
    from PIL import Image
    check_budget(len(gallery)+len(extra),len(queries))
    if not extra or len(extra)>32:
        raise ValueError("Need 1 to 32 pending names")
    for key in ("id","session","day","related_group"):
        if {r[key] for r in queries}.intersection(r[key] for r in extra):
            raise ValueError("Validation overlap")
    audit = SimilarityAudit()
    for row,raw in read_crops(store,gallery+queries+extra,check):
        before = sum(audit.counts.values())
        with Image.open(BytesIO(raw),formats=["PNG"]) as im:
            audit.add(row,signature(im),check)
        if row in extra and sum(audit.counts.values())!=before:
            raise ValueError("Repeated candidate")
    if audit.counts["cross_split"]:
        raise ValueError("Validation similarity conflict")


def run(store, folder, check):
    import numpy as np
    start = time.monotonic()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest, prior = load("manifest"), load("coat-probe")
    gallery,queries = partition(manifest,load("similarity"))
    version = manifest["dataset_version"]
    if prior["version"]!=version:
        raise ValueError("Changed gallery")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Changed reviews")
        return pending(store,days)
    extra = verify()
    screen(store,gallery,queries,extra,check)
    train = cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),
                          prior["scores"]["combined"]["feature_sha256"])
    def vectors(rows):
        return np.stack([describe(raw)["combined"] for _,raw in read_crops(store,rows,check)])
    test = vectors(queries)
    extended = np.vstack((train,vectors(extra)))
    with store.connect() as db:
        marks = flags([json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",
                                             (s["id"],)).fetchone()[0]) for s in queries])
    results = {}
    for name,rows,data in (("base",gallery,train),("assisted",gallery+extra,extended)):
        check()
        model,predictions = predict(rows,data,test,marks)
        calls = {k:[p[k][0] if p[k] else "Abstain" for p in predictions]
                 for k in ("ridge","daily","agreement")}
        results[name] = dict(model=model,count=len(rows),selection=digest(rows),calls=calls,
                             scores={k:score(queries,values) for k,values in calls.items()})
    if verify()!=extra:
        raise ValueError("Votes changed during fit")
    report = dict(dataset=version,queries=digest(queries),config=CONFIG,results=results,
                  provisional=extra,revision=subprocess.check_output(
                      ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  timestamp=datetime.now(UTC).isoformat(),elapsed_s=time.monotonic()-start)
    save(folder/("prospective-"+digest(report)[:16]+".json"),report)
    print(report["elapsed_s"],digest(report)[:16])
    for name,r in results.items():
        print(name,r["count"],{k:totals(m) for k,m in r["scores"].items()})


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    with diagnostic(True) as check:
        config = json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.folder,check)
