"""Compare the same recording with and without the previous-box repeat check."""
from datetime import datetime,UTC
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from clip_metrics import score
from clip_sensitivity import scenarios
from dashboard import ROOT,Store
from fit_guard import diagnostic
from private_identity import PrivateConsumer
from private_replay import RecordedClock,proposals,read_image,registered
from reader_trial import Feed
from recognition import digest
from reviewed_dataset import save


def align(sample,items,packet):
    if packet["simulated"] is not True or packet["frame_ms"]!=sample["ms"]:
        raise ValueError("Wrong clock or output mode")
    boxes=[d["box"] for d in sample["detections"]]
    if len(items)!=len(boxes):
        raise ValueError("Changed proposals")
    result=[dict(box=b,name=None) for b in boxes]
    for track in packet["tracks"]:
        x,y,w,h=track["box"]
        rect=tuple(round(v*d) for v,d in zip((x,y,x+w,y+h),(960,540,960,540)))
        matches=[i for i,item in enumerate(items) if item.box==rect]
        if len(matches)!=1 or result[matches[0]]["name"] is not None:
            raise ValueError("Ambiguous output location")
        result[matches[0]]["name"]=track["name"]
    return dict(ms=sample["ms"],detections=result)


def paired(store,key,samples,size,classify,rule,check):
    clock=RecordedClock()
    workers={k:PrivateConsumer(Feed(),classify,rule=rule,clock=clock,near_freeze=True,fresh=gate)
             for k,gate in (("baseline",False),("fixed","fixed"))}
    frames={k:[] for k in workers}
    try:
        for i,sample in enumerate(samples):
            check()
            image=read_image(store,key,i)
            items=proposals(sample,size)
            clock.ms=sample["ms"]
            for k,worker in workers.items():
                check()
                now=worker.checked=clock.monotonic()
                worker.feed.accept(SimpleNamespace(to_image=lambda:image),now,now)
                worker.process(SimpleNamespace(detect=lambda *args,**kwargs:items))
                frames[k].append(align(sample,items,json.loads(worker.mailbox.read())))
    finally:
        for worker in workers.values():
            worker.invalidate()
    return frames


def compare(key,index,edits,frames):
    differences=[]
    for i,(before,after) in enumerate(zip(frames["baseline"],frames["fixed"],strict=True)):
        for j,(a,b) in enumerate(zip(before["detections"],after["detections"],strict=True)):
            if a["box"]!=b["box"]:
                raise ValueError("Different boxes")
            if a["name"]!=b["name"]:
                differences.append(dict(frame=i,detection=j,before=a["name"],after=b["name"]))
    results={}
    for k,rows in frames.items():
        run=dict(index=digest(index),session=key,frames=rows)
        results[k]={mode:score(key,index,review,run) for mode,review in edits.items()}
    return dict(differences=differences,results=results,frames=frames)


def run(store,path,notes,rule,check):
    start=time.monotonic()
    key,samples,size,classify,model,source,verify=registered(store,path,check)
    index=verify()
    edits=scenarios(store,key,index,notes)
    frames=paired(store,key,samples,size,classify,rule,check)
    report=compare(key,index,edits,frames)
    verify()
    report.update(scope="assistant-training-only",rule=rule,model=model,source=source,
                  index=digest(index),notes=digest(notes),elapsed_s=time.monotonic()-start,
                  timestamp=datetime.now(UTC).isoformat(),revision=subprocess.check_output(
                      ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    checksum=digest(report)
    save(path.parent/("clip-pair-"+checksum[:16]+".json"),report|dict(checksum=checksum))
    print(checksum[:16],report["elapsed_s"],len(report["differences"]))
    for k,r in report["results"].items():
        print(k,r["conservative"]["conditions"])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("notes",type=Path)
    parser.add_argument("--rule",choices=("ridge","agreement"),default="agreement")
    args=parser.parse_args()
    with diagnostic(True) as check:
        config=json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.path,json.loads(args.notes.read_text()),args.rule,check)
