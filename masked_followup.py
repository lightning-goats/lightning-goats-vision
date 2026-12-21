"""Audit completed masked reviews and replay the two original fits on later training crops."""
from datetime import UTC,datetime
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from assisted_trial import score,totals
from coat_probe import describe
from coat_ridge import CONFIG,predict
from coat_validation import partition
from crop_similarity import SimilarityAudit,signature
from dashboard import ROOT,Store
from fit_guard import diagnostic
from recognition import digest
from replay_inputs import cached_matrix,read_crops
from reviewed_dataset import snapshot,save
from sequence_identity import frozen_replay
from visibility_audit import flags


def select(prior,current,votes,day):
    samples={s["id"]:s for s in current["samples"] if s["split"]=="train"}
    extra=prior["provisional"]
    batches={r["batch"] for r in extra}
    # Include withheld-only batches from this experiment via the frozen vote list.
    named={}
    reviews=[]
    for item in votes:
        s=samples.get(item["crop_id"])
        if (not s or s["day"]!=item["day"] or item["expired"] or item["hint"]
                or s["revision"]!=1 or s["label"]!=item["first"]
                or s["reviewed_utc"]!=item["review_time"] or not
                datetime.fromisoformat(item["updated"])<datetime.fromisoformat(prior["timestamp"])
                <datetime.fromisoformat(item["review_time"])):
            raise ValueError("Invalid masked review history")
        if item["name"] is not None:
            named[s["id"]]=(item["name"],item["batch"])
        reviews.append(s)
    if not batches or named!={s["id"]:(s["label"],s["batch"]) for s in extra}:
        raise ValueError("Changed suggestions")
    for r in extra:
        if any(samples[r["id"]][k]!=r[k] for k in ("session","related_group","split","day")):
            raise ValueError("Changed recording provenance")
    queries=[s for s in samples.values() if s["day"]==day]
    if not queries or any(s["day"]>=day for s in reviews):
        raise ValueError("Later training day required")
    return reviews,queries


def run(store,path,day,version,check):
    import numpy as np
    from PIL import Image
    start=time.monotonic()
    folder=path.parent
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    prior=json.loads(path.read_text())
    manifest=load("manifest")
    if (path.name!="prospective-"+digest(prior)[:16]+".json" or prior["config"]!=CONFIG
            or prior["dataset"]!=manifest["dataset_version"]):
        raise ValueError("Changed original trial")
    gallery,_=partition(manifest,load("similarity"))
    extra=prior["provisional"]
    def verify():
        check()
        current=snapshot(store,json.loads((store.path.parent/"recording-days.json").read_text()),"America/Denver")
        if current["dataset_version"]!=version or not frozen_replay(manifest,current):
            raise ValueError("Changed reviews")
        with store.connect() as db:
            votes=[dict(row) for row in db.execute("""SELECT v.*,e.label AS first,e.updated AS review_time,
                EXISTS(SELECT 1 FROM visual_suggestions WHERE crop_id=v.crop_id) AS hint
                FROM masked_votes v LEFT JOIN crop_events e ON v.crop_id=e.crop_id AND e.revision=1
                WHERE v.updated<? ORDER BY v.crop_id""",(prior["timestamp"],))]
        return select(prior,current,votes,day)
    reviews,queries=verify()
    if any(r["day"]>=day for r in gallery):
        raise ValueError("Expected earlier references")
    for field in ("id","session","related_group"):
        if {r[field] for r in gallery+reviews}&{r[field] for r in queries}:
            raise ValueError("Related test view")
    audit=SimilarityAudit()
    vectors={}
    need={r["id"] for r in reviews+queries}
    for row,raw in read_crops(store,gallery+reviews+queries,check):
        with Image.open(BytesIO(raw),formats=["PNG"]) as im:
            audit.add(dict(row,split="query") if row["day"]==day else row,signature(im),check)
        if row["id"] in need:
            vectors[row["id"]]=describe(raw)["combined"]
    if audit.counts["cross_split"]:
        raise ValueError("Similar training and query images")
    train=cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),
                        load("coat-probe")["scores"]["combined"]["feature_sha256"])
    with store.connect() as db:
        marks=flags([json.loads(db.execute("SELECT provenance FROM crops WHERE id=?",
                                          (q["id"],)).fetchone()[0]) for q in queries])
    test=np.stack([vectors[q["id"]] for q in queries])
    results={}
    for arm,rows in (("base",[]),("assisted",extra),("reviewed",reviews)):
        check()
        matrix=np.vstack([train]+[vectors[r["id"]] for r in rows])
        model,pred=predict(gallery+rows,matrix,test,marks)
        if arm!="reviewed" and model!=prior["results"][arm]["model"]:
            raise ValueError("Original fit not reproduced")
        calls={k:[p[k][0] if p[k] else "Abstain" for p in pred] for k in ("ridge","daily","agreement")}
        results[arm]=dict(model=model,count=len(matrix),calls=calls,
                          scores={k:score(queries,v) for k,v in calls.items()})
    if verify()!=(reviews,queries):
        raise ValueError("Review changed during test")
    report=dict(scope="training",source=digest(prior),dataset=version,config=CONFIG,day=day,
                reviews=reviews,queries=queries,results=results,similarity=audit.report(),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=time.monotonic()-start)
    key=digest(report)
    save(folder/("masked-followup-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"],audit.counts)
    for arm,r in results.items():
        print(arm,r["count"],{k:totals(s) for k,s in r["scores"].items()})


if __name__=="__main__":
    import sys
    config=json.loads((ROOT/"config.json").read_text())
    with diagnostic(True) as check:
        run(Store(ROOT/config["database"],config),Path(sys.argv[1]),sys.argv[2],sys.argv[3],check)
