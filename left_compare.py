"""Paired left-edge detection diagnostics on indexed 720p training footage."""
from datetime import datetime,UTC
import json
from pathlib import Path
import subprocess

from clip_review import frame
from dashboard import ROOT,Store
from recognition import digest
from recording_probe import LEFT
from regions import iou
from reviewed_dataset import save
from sequence_identity import associate,read_index,validate
from tracking import MAX_ANIMALS


def merge(base,crop,index):
    if (base.get("region") or crop.get("region")!=list(LEFT) or index["size"]!=[1280,720]
            or any(base[k]!=crop[k] for k in ("detector","source","proposal_floor"))
            or base["proposal_floor"]!=.2):
        raise ValueError("Different inputs or views")
    for trace in (base,crop):
        validate(trace,index)
    rows=[]
    for a,b in zip(base["frames"],crop["frames"],strict=True):
        items=a["items"].copy()
        for candidate in b["items"]:
            x,y,r,v=candidate["box"]
            if y<=82 or r>=638:
                raise ValueError("Invalid crop seam")
            if all(iou(p["box"],candidate["box"])<.45 for p in items):
                items.append(candidate)
        if len(items)>MAX_ANIMALS:
            raise ValueError("Over capacity")
        rows.append(dict(timestamp=a["timestamp"],items=items))
    return dict(base,frames=rows,region="full-plus-left",parents=[digest(base),digest(crop)])


def summarize(trace,notes,index):
    samples={}
    for mark in notes["frames"]:
        i=mark["index"]
        if type(i) is not int or i in samples or not 0<=i<len(index["frames"]):
            raise ValueError("Invalid reference index")
        f=index["frames"][i]
        if mark["hash"]!=f["hash"] or mark["ms"]!=f["ms"]:
            raise ValueError("Changed reference")
        samples[i]=mark["box"]
    votes=[dict(ridge=None) for f in trace["frames"] for d in f["items"]]
    frames=associate(trace,votes)
    # A single uncontested box on the left edge is a continuity proxy only.
    lengths={}
    hits=[]
    streak=longest=0
    prior=None
    for i,f in enumerate(frames):
        items=f["detections"]
        if i in samples and any(iou(d["box"],samples[i])>=.5 for d in items):
            hits.append(i)
        edge=[d for d in items if d["box"][0]<=2 and d["box"][1]>=360 and not d["blocked"]]
        key=edge[0]["track"] if len(edge)==1 else None
        streak=0 if key is None else streak+1 if key==prior else 1
        prior=key
        longest=max(longest,streak)
        if streak:
            lengths[str(i)]=streak
    return dict(proposals=len(votes),edge_frames=len(lengths),longest=longest,
                streaks=lengths,marked=len(samples),hits=hits)


def run(store,base,crop,notes):
    key=base["source"]
    if key!=notes["session"]:
        raise ValueError("Wrong training session")
    with store.connect() as db:
        index=read_index(store,db,key)
    for mark in notes["frames"]:
        frame(store,key,mark["index"],image=True)
    combined=merge(base,crop,index)
    results={name:summarize(trace,notes,index) for name,trace in
             (("full",base),("left",crop),("combined",combined))}
    return dict(results=results,trace=combined,notes=digest(notes),index=digest(index))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("base","crop","notes"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    report=run(store,*(json.loads(p.read_text()) for p in (args.base,args.crop,args.notes)))
    report.update(timestamp=datetime.now(UTC).isoformat(),revision=subprocess.check_output(
        ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    checksum=digest(report)
    save(store.path.parent/("left-compare-"+checksum[:16]+".json"),report|dict(checksum=checksum))
    print(checksum[:16],report["results"])
