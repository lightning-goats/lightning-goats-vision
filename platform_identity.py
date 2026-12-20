"""Offline identity replay for a single annotated platform encounter."""
import argparse
from datetime import datetime,UTC
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import time

from coat_probe import describe
from coat_ridge import predict
from coat_validation import partition
from crop_queue import MAX_IMAGE
from dashboard import ROOT,Store
from detector_sweep import check_sample
from fit_guard import diagnostic
from identity import IdentityGate,Observation
from motion_audit import compare
from recognition import digest,NAMES
from recurring_views import unchanged
from regions import padded_box,thumbnail,iou
from replay_inputs import cached_matrix
from reviewed_dataset import save,snapshot
from tracking import appearance
from visibility_audit import flags


def exclude(gallery,manifest,source):
    samples = [s for s in manifest["samples"] if s["session"]==source]
    if (not samples or any(s["split"]!="train" for s in samples+gallery)
            or len({s["day"] for s in samples})!=1):
        raise ValueError("Expected reviewed training encounter")
    banned = {(key,s[key]) for s in samples for key in ("day","session","related_group")}
    fit = [i for i,r in enumerate(gallery) if all((k,r[k]) not in banned for k in ("day","session","related_group"))]
    if not set(NAMES)<={gallery[i]["label"] for i in fit}:
        raise ValueError("Missing identity")
    return fit,samples


def reviewed(samples,metadata,anchors,trace):
    names = {s["label"] for s in samples}
    if len(names)!=1 or not names<=set(NAMES):
        raise ValueError("Ambiguous reference")
    seen = set()
    for s,p in zip(samples,metadata,strict=True):
        i = round((p["offset_s"]-.1)*5)
        if not 0<=i<len(trace["frames"]):
            raise ValueError("Missing reviewed frame")
        frame = trace["frames"][i]
        if (p["session"]!=s["session"] or p["detector"]!=trace["detector"]
                or p["frame_size"]!=[1920,1080] or abs(p["offset_s"]-frame["timestamp"])>.04
                or iou(anchors["boxes"][i],p["box"])<.5 or len(frame["items"])!=1
                or iou(frame["items"][0]["box"],p["box"])<.5):
            raise ValueError("Unaligned review")
        seen.add(i)
    if len(seen)<3:
        raise ValueError("Need three distinct reviewed frames")
    return names.pop(),sorted(seen)


def decode(stream,trace,check):
    import av
    from av.codec.hwaccel import HWAccel
    from pascal_probe import telemetry,check_headroom
    check_headroom(telemetry())
    import numpy as np
    size=tuple(trace.get("frame_size",(1920,1080)))
    if size not in ((1920,1080),(1280,720)):
        raise ValueError("Unsupported dimensions")
    vectors,geometry = [],[]
    with av.open(stream,format="matroska",options={"protocol_whitelist":"file"},
                 hwaccel=HWAccel("cuda",allow_software_fallback=False)) as video:
        codec=video.streams.video[0].codec_context
        if (codec.width,codec.height)!=size:
            raise ValueError("Unexpected geometry")
        codec.thread_count=1
        index=0
        for n,frame in enumerate(video.decode(video=0)):
            if not codec.is_hwaccel:
                raise ValueError("Hardware decode unavailable")
            if n%30==0:
                print("Decoded",n,flush=True)
                check_headroom(telemetry())
            if n%10==0:
                check()
            if n>300 or frame.time is None or (frame.width,frame.height)!=size:
                raise ValueError("Unexpected frame")
            row=trace["frames"][index]
            if frame.time<row["timestamp"]-.0005:
                continue
            if abs(frame.time-row["timestamp"])>.0005:
                raise ValueError("Recording timestamps changed")
            if row["items"]:
                image=frame.to_image()
            for item in row["items"]:
                b=item["box"]
                if max(abs(a-v) for a,v in zip(appearance(image,b),item["appearance"],strict=True))>2/255:
                    raise ValueError("Recording colors changed")
                box=padded_box(b,image.size,.06)
                raw=thumbnail(image.crop(box),448,MAX_IMAGE)
                vectors.append(describe(raw)["combined"])
                geometry.append(dict(frame_size=image.size,box=b,crop_box=box,session=trace["source"],
                                     captured_utc=row["timestamp"]))
            index+=1
            if index==len(trace["frames"]):
                return (np.stack(vectors) if vectors else np.empty((0,630))),flags(geometry)
    raise ValueError("Incomplete recording")


def score(ids,stamps,predictions,truth,method):
    gate=IdentityGate(NAMES)
    rows=[]
    it=iter(predictions)
    prior=None
    switches=correct=wrong=0
    for tick,(track,stamp) in enumerate(zip(ids,stamps,strict=True)):
        claim=next(it)[method] if track is not None else None
        vote=claim[0] if claim else None
        # Each accepted classifier decision is one binary vote, never a probability.
        obs=[] if track is None else [Observation(track,{vote:1.} if vote else {})]
        name=gate.update("recorded",tick,obs).get(track)
        if name:
            switches+=int(prior is not None and name!=prior)
            prior=name
            correct+=int(name==truth)
            wrong+=int(name!=truth)
        rows.append([round(stamp*1000),track,vote,name])
    if next(it,None) is not None:
        raise ValueError("Excess predictions")
    return dict(rows=rows,switches=switches,correct=correct,wrong_ms=wrong*200,
                unnamed_ms=(len(rows)-correct-wrong)*200)


def run(folder,path,trace,anchors,store,check):
    start=time.monotonic()
    def load(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest=load("manifest")
    gallery,_=partition(manifest,load("similarity"))
    def verify():
        check()
        days=json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Reviews changed")
    verify()
    if path.parent.resolve()!=store.path.parent.resolve()/"recordings" or path.suffix!=".mkv" or path.stat().st_size>32*1024**2:
        raise ValueError("Expected short approved recording")
    with path.open("rb") as stream:
        session=file_digest(stream,"sha256").hexdigest()
        stream.seek(0)
        fit,samples=exclude(gallery,manifest,session)
        with store.connect() as db:
            check_sample(db,session,anchors)
        motion=compare(trace,anchors)["observed"]["motion"]
        ids=motion["sequence"]
        if motion["blocked"] or motion["changes"] or any(len(f["items"])!=int(k is not None)
                for f,k in zip(trace["frames"],ids,strict=True)):
            raise ValueError("Expected isolated encounter")
        truth,marks=reviewed(samples,[store.crops.review(s["id"])["provenance"] for s in samples],anchors,trace)
        vectors,geometry=decode(stream,trace,check)
    probe=load("coat-probe")
    if probe["version"]!=manifest["dataset_version"]:
        raise ValueError("Gallery changed")
    matrix=cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),
                         probe["scores"]["combined"]["feature_sha256"])
    check()
    model,pred=predict([gallery[i] for i in fit],matrix[fit],vectors,geometry)
    stamps=[f["timestamp"] for f in trace["frames"]]
    results={m:score(ids,stamps,pred,truth,m) for m in ("ridge","retrieval","daily","agreement")}
    verify()
    result=dict(source=digest([trace,anchors]),dataset=probe["version"],model=model,reference=truth,
                marks=marks,train=len(fit),results=results,predictions=pred,
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=time.monotonic()-start,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    save(folder/"platform-identity.json",result|dict(checksum=digest(result)))
    print(truth,marks,len(fit),result["elapsed_s"])
    for m,r in results.items():
        print(m,r["correct"],r["wrong_ms"],r["unnamed_ms"],[x[2] for x in r["rows"]])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","recording","trace","anchors"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--guarded",action="store_true")
    args=parser.parse_args()
    config=json.loads((ROOT/"config.json").read_text())
    with diagnostic(args.guarded) as check:
        run(args.folder,args.recording,json.loads(args.trace.read_text()),json.loads(args.anchors.read_text()),
            Store(ROOT/config["database"],config),check)
