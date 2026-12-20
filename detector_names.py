"""Replay saved training-day CUDA proposals through a frozen cross-day coat fit."""
from collections import Counter,defaultdict
from datetime import datetime,UTC
import json
from pathlib import Path
import subprocess
import time

from coat_probe import pixels,coat_features
from coat_ridge import predict
from crop_queue import assignments,recording_role
from dashboard import ROOT,Store
from day_curve import training_inputs
from detection import MEGADETECTOR
from exposure_review import checked
from fit_guard import diagnostic
from proposal_identity import filter_claims,measure
from recognition import digest,NAMES
from recurring_views import select
from regions import iou,padded_box
from replay_inputs import read_crops
from reviewed_dataset import save
from snapshot_archive import training_scene
from vertical_coat import blend,transitions,CONFIG
from visibility_audit import flags


def inventory(store,gallery):
    wanted={r["id"]:r for r in gallery}
    reports={}
    crops={}
    with store.connect() as db:
        db.execute("BEGIN")
        roles=assignments(db)
        for key,raw in db.execute("""SELECT checksum,report FROM snapshot_runs JOIN dataset_roles
                ON identifier=checksum WHERE kind='session' AND split='train' ORDER BY checksum"""):
            r=json.loads(raw)
            if r.get("backend")!="cuda" or r.get("channel")!=13:
                continue
            if (not training_scene(db,dict(session=key,received=r["received"]),dict(source=key,received=r["received"]))
                    or r["detector"]!=MEGADETECTOR or r["threshold"]!=.4 or len(r["detections"])!=r["proposals"]):
                raise ValueError("Changed detector archive")
            reports[key]=r
        for item in store.crops.export_samples(db):
            m=item["provenance"]
            key=m["session"]
            if key not in reports or m.get("origin")!="instar-snapshot" or m.get("proposal"):
                continue
            split,day=recording_role(item,roles)
            idx=key,tuple(m["box"])
            if (split!="train" or m["captured_utc"]!=reports[key]["received"] or idx in crops
                    or m.get("backend")!="cuda" or m["channel"]!=13 or m["detector"]!=MEGADETECTOR
                    or m["frame_size"]!=[1280,720] or list(padded_box(m["box"],m["frame_size"],.08))!=m["crop_box"]):
                raise ValueError("Mismatched crop")
            canonical=item.get("duplicate_of",item["id"])
            ref=wanted.get(canonical)
            if ref and (ref["session"]!=key or ref["day"]!=day or ref["label"]!=item["label"]):
                raise ValueError("Conflicting canonical target")
            crops[idx]=dict(id=item["id"],canonical=canonical,session=key,day=day,split=split,
                            label=item["label"],revision=item["revision"],meta=m,eligible=bool(ref))
    rows=[]
    excluded=[]
    for key,report in reports.items():
        group=[]
        for entry in report["detections"]:
            target=crops.pop((key,tuple(entry["box"])))
            if round(entry["score"],5)!=target["meta"]["score"]:
                raise ValueError("Changed detector confidence")
            group.append(target)
        (rows if all(r["eligible"] for r in group) else excluded).extend(group)
    if crops or not rows:
        raise ValueError("Incomplete proposal inventory")
    return reports,rows,excluded


def replay(gallery,matrix,rows,vectors,prior,check):
    marks=flags([r["meta"] for r in rows])
    predictions=[None]*len(rows)
    for day in sorted({r["day"] for r in rows}):
        check()
        fit,_=select(gallery,day,None,"baseline")
        test=[i for i,r in enumerate(rows) if r["day"]==day]
        model,p=predict([gallery[i] for i in fit],matrix[fit],vectors[test],[marks[i] for i in test])
        if model!=prior["models"][day]:
            raise ValueError("Different cross-day model")
        for i,values in zip(test,p,strict=True):
            predictions[i]=values
    return predictions


def rules(rows,predictions,method):
    choices=[p[method][0] if p[method] else None for p in predictions]
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["session"]].append(i)
    trials={}
    for floor in (.4,.5,.6,.7,.8):
        result=[None]*len(rows)
        for group in groups.values():
            boxes=[rows[i]["meta"]["box"] for i in group]
            calls=filter_claims(boxes,[choices[i] for i in group])
            for i,name in zip(group,calls,strict=True):
                if rows[i]["meta"]["score"]>=floor:
                    result[i]=name
        trials[str(floor)]=result
    return {"raw":choices,**trials}


def run(source,cache,archive,check):
    import numpy as np
    start=time.monotonic()
    base,gallery,matrix,_,meta,verify=training_inputs(source,check)
    data,report=map(checked,(cache,archive))
    if data["source"]!=digest(base) or data["config"]!=CONFIG or report["version"]!=base["version"]:
        raise ValueError("Changed inputs")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    reports,rows,excluded=inventory(store,gallery)
    prior=report["results"]["middle"]
    refs=blend(matrix,np.asarray(data["data"]),"middle")
    vectors={r["id"]:v for r,v in zip(gallery,refs,strict=True)}
    extras=[r for r in rows if r["id"] not in vectors]
    for r,raw in read_crops(store,extras,check):
        rgb=pixels(raw)[0]
        vectors[r["id"]]=blend(coat_features(rgb)["combined"][None],transitions(rgb)[None],"middle")[0]
    predicted=replay(gallery,refs,rows,np.stack([vectors[r["id"]] for r in rows]),prior,check)
    negative=[]
    for r,m,p in zip(gallery,meta,prior["predictions"],strict=True):
        if r["label"] in NAMES:
            continue
        evidence=reports.get(r["session"])
        if not evidence or evidence["received"]!=m["captured_utc"]:
            raise ValueError("Missing negative source")
        negative.append(dict(id=r["id"],label=r["label"],source=m.get("proposal","automatic"),
                       proposed=len(evidence["detections"]),score=m.get("score"),prediction=p,
                       overlap=max((iou(d["box"],m["box"]) for d in evidence["detections"]),default=0)))
    trials={}
    for method in ("ridge","daily","agreement"):
        trials[method]={k:dict(calls=v,metrics=measure(rows,v)) for k,v in rules(rows,predicted,method).items()}
        print(method,{k:(x["metrics"]["correct"],x["metrics"]["wrong"]) for k,x in trials[method].items()})
    verify()
    if digest(inventory(store,gallery))!=digest((reports,rows,excluded)):
        raise ValueError("Changed proposal reviews")
    stats=dict(frames=len(reports),excluded_frames=len({r["session"] for r in excluded}),
               excluded_boxes=len(excluded),duplicates=len(extras),labels=Counter(r["label"] for r in rows))
    output=dict(version=base["version"],source=digest([data,report,reports]),stats=stats,
                rows=rows,predictions=predicted,negative=negative,trials=trials,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3))
    key=digest(output)
    check()
    save(source.parent/("detector-names-"+key[:16]+".json"),output|dict(checksum=key))
    print(key[:16],output["elapsed_s"],stats)


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:]),check)
