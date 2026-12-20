"""Synthetic two-track motion controls using screened training crops and a held-out training day."""
from datetime import datetime,UTC
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from coat_ridge import prepare
from coat_validation import partition
from dashboard import ROOT,Store
from exposure_review import checked
from fit_guard import diagnostic
from private_identity import PrivateConsumer
from private_replay import RecordedClock
from reader_trial import Feed
from recognition import NAMES,digest
from recurring_views import unchanged
from regions import padded_box
from replay_inputs import cached_matrix,read_crops
from reviewed_dataset import snapshot,save

STEPS=(0,6,6,6,0,0,0,0,1,1,1,1,1,3,3,3,3,3)


def border(length):
    # Select only native crops for which the worker can recover every pixel.
    return next((d for d in range(length//2) if d==round(.06*(length-2*d))),None)


def choose(store,gallery,fold,day,names,check):
    from PIL import Image
    eligible=[r for r,p in zip(gallery,fold["predictions"],strict=True)
              if r["split"]=="train" and r["day"]==day and r["label"] in names
              and p["ridge"] and p["ridge"][0]==r["label"]]
    selected={}
    for r,raw in read_crops(store,eligible,check):
        if r["label"] in selected:
            continue
        with Image.open(BytesIO(raw),formats=["PNG"]) as im:
            if min(im.size)<64 or max(im.size)>320 or None in map(border,im.size):
                continue
            selected[r["label"]]=(r["id"],im.convert("RGB"))
    if set(selected)!=set(names):
        raise ValueError("Need eligible examples for both tracks")
    return [selected[n] for n in names]


def scene(pair,i):
    from PIL import Image
    image=Image.new("RGB",(960,540),"gray")
    boxes=[]
    for (key,im),left in zip(pair,(40+sum(STEPS[:i+1]),490+6*i),strict=True):
        w,h=im.size
        x,y=border(w),border(h)
        rect=(left,100,left+w,100+h)
        box=(left+x,100+y,left+w-x,100+h-y)
        if padded_box(box,image.size,.06)!=rect:
            raise ValueError("Mismatched extraction")
        image.paste(im,rect)
        boxes.append(box)
    return image,boxes


def evaluate(pair,classify,check):
    clock=RecordedClock()
    workers={k:PrivateConsumer(Feed(),classify,rule="ridge",clock=clock,near_freeze=True,fresh=f)
             for k,f in (("global",False),("local","fixed"))}
    rows=[]
    try:
        for i,step in enumerate(STEPS):
            check()
            clock.ms=100+200*i
            now=clock.monotonic()
            image,boxes=scene(pair,i)
            items=[SimpleNamespace(box=b,score=1.) for b in boxes]
            if i%2:
                items.reverse()
            row=dict(step=step)
            for key,worker in workers.items():
                worker.checked=now
                worker.feed.accept(SimpleNamespace(to_image=lambda:image),now,now)
                worker.process(SimpleNamespace(detect=lambda *a,**kw:items))
                packet=json.loads(worker.mailbox.read())
                if packet["simulated"] is not True or packet["frame_ms"]!=clock.ms:
                    raise ValueError("Bad simulated output")
                shown=[None,None]
                for t in packet["tracks"]:
                    index=int(t["box"][0]>=.5)
                    if shown[index] is not None:
                        raise ValueError("Duplicated location")
                    shown[index]=t["name"]
                row[key]=shown
                row[key+"_reset"]=worker.records[-1].get("interruption")
            rows.append(row)
    finally:
        for worker in workers.values():
            worker.invalidate()
    return rows


def run(store,path,day,name,check):
    start=time.monotonic()
    source=checked(path)
    folder=path.parent
    def load(n):
        return json.loads((folder/(n+".json")).read_text())
    manifest=load("manifest")
    gallery,_=partition(manifest,load("similarity"))
    def verify():
        check()
        days=json.loads((store.path.parent/"recording-days.json").read_text())
        if (days.get(day)!="train" or source["omitted"] is not None or
                not unchanged(manifest,snapshot(store,days,"America/Denver")) or
                source["version"]!=manifest["dataset_version"] or source["selection"]!=digest(gallery)):
            raise ValueError("Changed inputs")
    verify()
    fold=source["results"]["none"]
    names=[name,"Newton" if name!="Newton" else "Nova"]
    pair=choose(store,gallery,fold,day,names,check)
    related={(k,r[k]) for r in gallery if r["day"]==day for k in ("session","related_group")}
    keep=[i for i,r in enumerate(gallery) if r["day"]!=day and not any(
        (k,r[k]) in related for k in ("session","related_group"))]
    matrix=cached_matrix((folder/"proposal-gallery.f64").read_bytes(),len(gallery),source["feature_sha256"])
    model,classify=prepare([gallery[i] for i in keep],matrix[keep])
    if model!=fold["models"][day]:
        raise ValueError("Different model")
    rows=evaluate(pair,classify,check)
    verify()
    report=dict(source=digest(source),model=model,day=day,names=names,ids=[r[0] for r in pair],
                frames=rows,timestamp=datetime.now(UTC).isoformat(),elapsed_s=time.monotonic()-start,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    key=digest(report)
    save(folder/("paired-motion-"+key[:16]+".json"),report|dict(checksum=key))
    print(name,key[:16],report["elapsed_s"])
    for mode in ("global","local"):
        print(mode,["".join("-" if r[mode][j] is None else "+" if r[mode][j]==n else "!"
                            for r in rows) for j,n in enumerate(names)])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("day")
    parser.add_argument("name",choices=NAMES)
    args=parser.parse_args()
    with diagnostic(True) as check:
        config=json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.report,args.day,args.name,check)
