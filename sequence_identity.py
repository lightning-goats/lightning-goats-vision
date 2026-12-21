"""Recompute anonymous tracks and fresh votes on a complete indexed training recording."""
from clip_timing import aligned
import argparse
from datetime import UTC,datetime
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import time

from clip_review import permitted
from clip_store import LIMIT,PATTERN
from coat_ridge import predict
from coat_validation import partition
from dashboard import ROOT,Store
from fit_guard import diagnostic
from identity import EdgeGate,IdentityGate,Observation
from platform_identity import decode
from recognition import digest,NAMES
from recurring_views import unchanged
from replay_inputs import cached_matrix
from reviewed_dataset import save,snapshot
from tracking import Detection,Tracker,MAX_ANIMALS


def select(gallery,manifest,session,day):
    samples=[s for s in manifest["samples"] if s["session"]==session]
    if (any(r["split"]!="train" for r in gallery+samples)
            or any(s["day"]!=day for s in samples)):
        raise ValueError("Invalid training selection")
    groups={s["related_group"] for s in samples}
    keep=[i for i,r in enumerate(gallery) if r["day"]!=day and r["session"]!=session
          and r["related_group"] not in groups]
    if not set(NAMES)<={gallery[i]["label"] for i in keep}:
        raise ValueError("Incomplete reference classes")
    return keep


def validate(trace,index):
    if (trace["status"]!="measured" or trace["hz"]!=5 or trace["threshold"]!=.4
            or trace.get("frame_size",[1920,1080])!=index["size"]
            or not 12<=len(trace["frames"])<=30):
        raise ValueError("Invalid motion report")
    w,h=index["size"]
    for i,(frame,marked) in enumerate(zip(trace["frames"],index["frames"],strict=True)):
        ms=round(frame["timestamp"]*1000)
        if (ms!=marked["ms"] or not aligned(i,ms) or len(frame["items"])>MAX_ANIMALS):
            raise ValueError("Unaligned detections")
        for item in frame["items"]:
            x,y,r,b=item["box"]
            if (not all(type(v) is int for v in item["box"]) or not 0<=x<r<=w or not 0<=y<b<=h
                    or not .4<=item["score"]<=1 or len(item["appearance"])!=27
                    or not all(0<=v<=1 for v in item["appearance"])):
                raise ValueError("Invalid detector input")


def associate(trace,predictions,*,edge_px=None):
    tracker=Tracker("motion")
    gate=(IdentityGate(NAMES) if edge_px is None else
          EdgeGate(NAMES,trace.get("frame_size",[1920,1080]),edge_px=edge_px))
    frames=[]
    offset=0
    for tick,f in enumerate(trace["frames"]):
        inputs=[Detection(tuple(x["box"]),tuple(x["appearance"])) for x in f["items"]]
        epoch=f.get("epoch","clip")
        matches=tracker.step(epoch,tick,inputs)
        votes=[]
        details=[]
        for m,d,p in zip(matches,inputs,predictions[offset:offset+len(inputs)],strict=True):
            claim=p["ridge"]
            name=claim[0] if claim else None
            votes.append(Observation.from_match(m,{name:1.} if name else {},d.box))
            details.append(dict(track=m.track,box=list(d.box),blocked=m.obstructed,
                                vote=name,reference=claim[1] if claim else None,margin=claim[2] if claim else None))
        offset+=len(inputs)
        shown=gate.update(epoch,tick,votes)
        for d in details:
            d["name"]=shown.get(d["track"])
        frames.append(dict(ms=round(f["timestamp"]*1000),detections=details))
    if offset!=len(predictions):
        raise ValueError("Unpaired predictions")
    return frames


def project(frames):
    return [dict(ms=f["ms"],detections=[dict(box=d["box"],name=d["name"]) for d in f["detections"]])
            for f in frames]


def register(store,session,index,report):
    run=dict(session=session,index=digest(index),frames=project(report["frames"]),
             model=report["model"],source=digest(report))
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if read_index(store,db,session)!=index:
            raise ValueError("Clip changed")
        prior=db.execute("SELECT report FROM clip_runs WHERE session=?",(session,)).fetchone()
        if prior:
            old=json.loads(prior[0])
            if old.pop("checksum")!=digest(old) or any(old[k]!=run[k] for k in ("session","index","frames","model")):
                raise ValueError("Existing run differs")
        else:
            db.execute("INSERT INTO clip_runs VALUES (?,?)",(session,json.dumps(run|dict(checksum=digest(run)))))
        from clip_events import publish
        publish(db,store.path.parent,session,index,report)
        return "matched existing decisions" if prior else "registered"


def read_index(store,db,session):
    row=db.execute("SELECT manifest FROM clip_index WHERE session=?",(session,)).fetchone()
    if not row or not permitted(db,store.path.parent,session,json.loads(row[0])):
        raise ValueError("Training session required")
    return json.loads(row[0])


def frozen_replay(frozen,current):
    # Additional reviews cannot change the fitted inputs of a historical comparison.
    # Require every original revision, label, role and provenance field to match.
    ids={s["id"] for s in frozen["samples"]}
    rows=[s for s in current["samples"] if s["id"] in ids]
    return len(ids)==len(rows) and unchanged(frozen,current|dict(samples=rows))


def run(store,folder,path,trace,check,*,comparison=None):
    start=time.monotonic()
    root=store.path.parent
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest=load("manifest")
    gallery,_=partition(manifest,load("similarity"))
    def verify():
        check()
        days=json.loads((root/"recording-days.json").read_text())
        current=snapshot(store,days,"America/Denver")
        if not frozen_replay(manifest,current):
            raise ValueError("Reviews changed")
        return current
    current=verify()
    base=(root/"recordings").resolve()
    managed=path.parent.resolve()==base/"sequences"
    if (path.suffix!=".mkv" or path.stat().st_size>LIMIT or
            (not managed and path.parent.resolve()!=base)):
        raise ValueError("Invalid recording")
    session=trace["source"]
    with store.connect() as db:
        index=read_index(store,db,session)
    validate(trace,index)
    if comparison is None:
        if "region" in trace:
            raise ValueError("Cropped trials cannot replace registered decisions")
    elif (trace.get("region")!="full-plus-left" or comparison["index"]!=digest(index)
          or comparison["trace"]!=trace):
        raise ValueError("Invalid private comparison")
    if managed and (path.is_symlink() or not PATTERN.fullmatch(path.name) or path.stem[-64:]!=session):
        raise ValueError("Changed recording")
    fit=select(gallery,current,session,index["day"])
    with (root/"models"/"mdv6.onnx").open("rb") as model_file:
        if file_digest(model_file,"sha256").hexdigest()!=trace["detector"]:
            raise ValueError("Detector changed")
    with path.open("rb") as stream:
        if file_digest(stream,"sha256").hexdigest()!=session:
            raise ValueError("Changed source")
        stream.seek(0)
        check()
        vectors,marks=decode(stream,trace,check)
    probe=load("coat-probe")
    if probe["version"]!=manifest["dataset_version"]:
        raise ValueError("Gallery changed")
    matrix=cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),
                         probe["scores"]["combined"]["feature_sha256"])
    check()
    model,pred=predict([gallery[i] for i in fit],matrix[fit],vectors,marks)
    frames=associate(trace,pred)
    if fit!=select(gallery,verify(),session,index["day"]):
        raise ValueError("Query relationships changed")
    report=dict(session=session,index=digest(index),trace=digest(trace),model=model,train=len(fit),
                dataset=probe["version"],frames=frames,elapsed_s=time.monotonic()-start,
                timestamp=datetime.now(UTC).isoformat(),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    if comparison is not None:
        report.update(scope="offline-left-comparison",comparison=digest(comparison),
                      edge_veto=associate(trace,pred,edge_px=2))
        checksum=digest(report)
        save(folder/("left-votes-"+checksum[:18]+".json"),report|dict(checksum=checksum))
        print(checksum[:18],len(pred),report["elapsed_s"])
        return
    save(folder/("sequence-"+digest(report)[:18]+".json"),report|dict(checksum=digest(report)))
    print(register(store,session,index,report),len(frames),len(pred),
          sum(d["name"] is not None for f in frames for d in f["detections"]),report["elapsed_s"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("folder","recording","trace"):
        parser.add_argument(field,type=Path)
    parser.add_argument("--left-comparison",action="store_true",
                        help="Score a frozen combined trace without writing playback decisions")
    args=parser.parse_args()
    config=json.loads((ROOT/"config.json").read_text())
    with diagnostic(True) as check:
        record=json.loads(args.trace.read_text())
        if args.left_comparison:
            if record.pop("checksum")!=digest(record):
                raise ValueError("Changed comparison")
            run(Store(ROOT/config["database"],config),args.folder,args.recording,record["trace"],check,
                comparison=record)
        else:
            run(Store(ROOT/config["database"],config),args.folder,args.recording,record,check)
