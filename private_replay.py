"""Paced private identity test on registered training review JPEGs and saved boxes."""
from datetime import UTC,datetime
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from clip_review import frame
from coat_ridge import prepare
from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from fit_guard import diagnostic
from private_identity import PrivateConsumer
from reader_trial import Feed
from recognition import digest
from recurring_views import unchanged
from replay_inputs import cached_matrix
from reviewed_dataset import save,snapshot
from sequence_identity import read_index,select
from sequence_preview import load


class RecordedClock:
    """Only the simulated consumer and its mailbox see the source timestamp."""
    ms=0

    def monotonic(self):
        return self.ms/1000

    def time_ns(self):
        return self.ms*1_000_000


def proposals(sample,size):
    w,h=size
    boxes=[]
    for d in sample["detections"]:
        x,y,r,b=d["box"]
        if not 0<=x<r<=w or not 0<=y<b<=h:
            raise ValueError("Invalid prediction")
        box=tuple(round(a*target/source) for a,source,target in zip((x,y,r,b),(w,h,w,h),(960,540,960,540)))
        if box[0]>=box[2] or box[1]>=box[3]:
            raise ValueError("Collapsed proposal")
        boxes.append(SimpleNamespace(box=box,score=1.))
    return boxes


def read_image(store,key,i):
    from PIL import Image
    raw=frame(store,key,i,image=True)
    with Image.open(BytesIO(raw),formats=["JPEG"]) as im:
        if im.size!=(960,540):
            raise ValueError("Unexpected review geometry")
        return im.convert("RGB")


def replay(store,key,samples,size,classify,rule,check,recorded=False,preload=False):
    if not 1<=len(samples)<=30:
        raise ValueError("Invalid replay length")
    images=[]
    if preload:
        for i in range(len(samples)):
            check()
            images.append(read_image(store,key,i))
    clock=RecordedClock() if recorded else time
    feed=Feed()
    worker=PrivateConsumer(feed,classify,rule=rule,clock=clock)
    rows=[]
    prior=None
    try:
        for i,sample in enumerate(samples):
            before=time.monotonic()
            check()
            checked_at=time.monotonic()
            image=images[i] if preload else read_image(store,key,i)
            boxes=proposals(sample,size)
            detector=SimpleNamespace(detect=lambda *a,**kw:boxes)
            ready=time.monotonic()
            if recorded:
                clock.ms=sample["ms"]
            elif prior is not None:
                time.sleep(max(0,prior+.2-time.monotonic()))
            now=clock.monotonic()
            # Use the actual elapsed time for the decoder clock. A long guard
            # pause represents a disconnected feed and must clear all evidence.
            gap=prior is not None and now-prior>.3
            if gap:
                worker.invalidate()
                feed=Feed()
                worker=PrivateConsumer(feed,classify,rule=rule,clock=clock)
                now=clock.monotonic()
            worker.checked=now if recorded else checked_at
            feed.accept(SimpleNamespace(to_image=lambda:image),now,now)
            started=time.monotonic()
            worker.process(detector)
            elapsed=(time.monotonic()-started)*1000
            packet=worker.mailbox.read()
            if packet and json.loads(packet)["simulated"] is not True:
                raise ValueError("Unexpected output mode")
            calls=sorted(t["name"] for t in json.loads(packet)["tracks"]) if packet else []
            baseline=sorted(d["name"] for d in sample["detections"] if d["name"])
            rows.append(dict(ms=sample["ms"],names=calls,original=baseline,elapsed_ms=round(elapsed,3),
                             guard_ms=round((checked_at-before)*1000,3),read_ms=round((ready-checked_at)*1000,3),
                             interval_ms=None if prior is None else round((now-prior)*1000,3),
                             gap=gap,interruption=worker.records[-1].get("interruption")))
            prior=now
    finally:
        worker.invalidate()
    end=worker.mailbox.read()
    if end and json.loads(end)["tracks"]:
        raise ValueError("Failed to clear")
    return rows


def registered(store,path,check):
    source=checked(path)
    key,_,samples=load(path,ROOT,with_frames=True)
    folder=path.parent
    def read(name):
        return json.loads((folder/(name+".json")).read_text())
    manifest,probe=read("manifest"),read("coat-probe")
    gallery,_=partition(manifest,read("similarity"))
    def verify():
        check()
        days=json.loads((store.path.parent/"recording-days.json").read_text())
        if not unchanged(manifest,snapshot(store,days,"America/Denver")):
            raise ValueError("Changed reviews")
        with store.connect() as db:
            index=read_index(store,db,key)
        if (days.get(index["day"])!="train" or digest(index)!=source["index"]
                or not probe["version"]==manifest["dataset_version"]==source["dataset"]):
            raise ValueError("Changed training selection")
        return index
    index=verify()
    keep=select(gallery,manifest,key,index["day"])
    train=cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),
                        probe["scores"]["combined"]["feature_sha256"])
    model,classify=prepare([gallery[i] for i in keep],train[keep])
    if model!=source["model"]:
        raise ValueError("Model does not reproduce")
    return key,samples,index["size"],classify,model,digest(source),verify


def run(store,path,rule,check,recorded=False,preload=False):
    start=time.monotonic()
    folder=path.parent
    key,samples,size,classify,model,source,verify=registered(store,path,check)
    rows=replay(store,key,samples,size,classify,rule,check,recorded,preload)
    verify()
    report=dict(preloaded=preload,clock="recorded" if recorded else "wall",rule=rule,source=source,model=model,frames=rows,elapsed_s=time.monotonic()-start,
                timestamp=datetime.now(UTC).isoformat(),revision=subprocess.check_output(
                    ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    checksum=digest(report)
    save(folder/("private-replay-"+checksum[:16]+".json"),report|dict(checksum=checksum))
    print(checksum[:16],report["elapsed_s"])
    print([(i,r["names"],r["original"],r["elapsed_ms"],r["gap"],r["interruption"]) for i,r in enumerate(rows)])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("--rule",choices=("ridge","daily","agreement"),default="agreement")
    parser.add_argument("--recorded",action="store_true",help="Simulate original frame times without scheduling delays")
    parser.add_argument("--preload",action="store_true",help="Stage up to 30 verified JPEGs in RAM before timing")
    args=parser.parse_args()
    with diagnostic(True) as check:
        config=json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.path,args.rule,check,args.recorded,args.preload)
