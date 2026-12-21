"""Freeze model decisions before independent reviews of later training images."""
from datetime import datetime, UTC
import json
from pathlib import Path

from coat_probe import describe
from coat_ridge import predict, CONFIG
from coat_validation import partition
from crop_queue import assignments, recording_role
from crop_similarity import SimilarityAudit
from draft_screen import screen
from recognition import digest
from replay_inputs import cached_matrix, read_crops
from reviewed_dataset import snapshot, save
from sequence_identity import frozen_replay
from visibility_audit import flags


def pending(db, day):
    roles = assignments(db)
    if roles.get(("day",day)) != "train":
        raise ValueError("Expected training day")
    rows = []
    for key,batch,stamp,raw in db.execute("""SELECT id,v.batch,v.updated,provenance
        FROM crops c JOIN masked_votes v ON v.crop_id=c.id
        WHERE v.day=? AND v.expired=0 AND c.label IS NULL AND c.revision=0
        AND NOT EXISTS(SELECT 1 FROM crop_events WHERE crop_id=c.id)
        AND NOT EXISTS(SELECT 1 FROM visual_suggestions WHERE crop_id=c.id)
        ORDER BY id""",(day,)):
        meta = json.loads(raw)
        if recording_role(dict(id=key,provenance=meta),roles)!=("train",day):
            raise ValueError("Invalid masked role")
        rows.append(dict(id=key,batch=batch,stamp=stamp,split="train",day=day,
                         session=meta["session"],provenance=meta,
                         related_group=meta.get("related_group",digest([meta["session"],meta["track"]]))))
    if not 1<=len(rows)<=32:
        raise ValueError("Expected one to 32 pending queries")
    return rows


def independent(gallery, queries, signatures):
    if max(r["day"] for r in gallery)>=min(r["day"] for r in queries):
        raise ValueError("Later queries required")
    for field in ("id","session","related_group"):
        if {s[field] for s in gallery} & {s[field] for s in queries}:
            raise ValueError("Related queries")
    index = SimilarityAudit()
    for s in gallery:
        index.seed(s,signatures[s["id"]])
    for s in queries:
        index.add(s|dict(split="query"),signatures[s["id"]])
    if index.counts["cross_split"]:
        raise ValueError("Training duplicate")
    return sum(index.counts.values())


def run(store,folder,day,check):
    import numpy as np
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest = load("manifest")
    gallery,_ = partition(manifest,load("similarity"))
    prior = load("coat-probe")
    if prior["version"]!=manifest["dataset_version"]:
        raise ValueError("Stale feature report")
    def verify():
        check()
        days = json.loads((store.path.parent/"recording-days.json").read_text())
        if days.get(day)!="train" or not frozen_replay(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Gallery changed")
        with store.connect() as db:
            db.execute("BEGIN")
            return pending(db,day)
    queries = verify()
    audit,_ = screen(store,check)
    repeats = independent(gallery,queries,{s["id"]:sig for s,sig in audit.entries})
    train = cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),
                          prior["scores"]["combined"]["feature_sha256"])
    test = np.stack([describe(raw)["combined"] for _,raw in read_crops(store,queries,check)])
    check()
    model,predictions = predict(gallery,train,test,flags([s["provenance"] for s in queries]))
    calls = [{k:p[k][0] if p[k] else "Abstain" for k in ("ridge","daily","agreement")}
             for p in predictions]
    stamp = datetime.now(UTC).isoformat()
    if verify()!=queries or len(calls)!=len(queries):
        raise ValueError("Pending reviews changed")
    report = dict(timestamp=stamp,day=day,model=model,config=CONFIG,gallery=digest(gallery),
                  queries=queries,calls=calls,repeats=repeats)
    name = "blind-"+digest(report)[:16]
    save(folder/(name+".json"),report)
    print(name,len(queries),repeats)


if __name__=="__main__":
    import argparse
    from dashboard import ROOT,Store
    from fit_guard import diagnostic
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("day")
    parser.add_argument("--guarded",action="store_true")
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    with diagnostic(args.guarded) as check:
        run(Store(ROOT/config["database"],config),args.folder,args.day,check)
