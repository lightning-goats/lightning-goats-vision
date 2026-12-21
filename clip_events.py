"""Anonymous review links for bounded training recordings. No identity votes or edits."""
from clip_timing import aligned
import json
from pathlib import Path
import re

from clip_review import permitted,media
from recognition import digest
from tracking import MAX_ANIMALS,overlapping,Tracker,Detection


def events(frames,size):
    """Find possible encounters from geometry and anonymous track continuity only."""
    w,h=size
    if (w,h) not in ((1280,720),(1920,1080)) or not 12<=len(frames)<=30:
        raise ValueError("Unexpected clip")
    timeline=[]
    markers=set()
    for i,f in enumerate(frames):
        items=f["detections"]
        if len(items)>MAX_ANIMALS or not aligned(i,f["ms"]):
            raise ValueError("Unaligned clip")
        current={}
        for d in items:
            k=d["track"]
            x,y,r,b=d["box"]
            if (type(k) is not int or k in current or type(d["blocked"]) is not bool
                    or any(type(n) is not int for n in (x,y,r,b)) or not 0<=x<r<=w or not 0<=y<b<=h):
                raise ValueError("Invalid track geometry")
            current[k]=d
        if overlapping([d["box"] for d in items]):
            markers.add(("overlap",i))
        if len(items)>=5:
            markers.add(("crowd",i))
        if i and len(current.keys()-timeline[-1].keys())>=2:
            markers.add(("arrivals",i))
        timeline.append(current)

    def distances(d):
        x,y,r,b=d["box"]
        return x,y,w-r,h-b

    for i,current in enumerate(timeline):
        for k,d in current.items():
            if i and k not in timeline[i-1]:
                earlier=next((j for j in range(i-2,max(-1,i-5),-1) if k in timeline[j]),None)
                if earlier is not None:
                    markers.add(("gap",earlier+1))
            if d["blocked"]:
                continue
            for side,distance in enumerate(distances(d)):
                if distance>2:
                    continue
                markers.add(("border",i))
                # Confirm sustained clearance on the same side, without bridging
                # a missed or contested track. Inspect both time directions.
                for direction,kind in ((1,"inward"),(-1,"outward")):
                    clear=0
                    for step in range(1,7):
                        j=i+direction*step
                        if not 0<=j<len(frames):
                            break
                        other=timeline[j].get(k)
                        if not other or other["blocked"]:
                            break
                        gap=distances(other)[side]
                        if gap<=2:
                            break
                        clear=clear+1 if gap>=size[side%2]*.01 else 0
                        if clear>=2:
                            markers.add((kind,i))
                            break
    # Coalesce sustained events, keeping separate types at the same frame.
    return [dict(kind=kind,frame=i,ms=frames[i]["ms"])
            for kind,i in sorted(markers,key=lambda x:(x[1],x[0]))
            if (kind,i-1) not in markers]


def anonymous(frames):
    tracker=Tracker("motion")
    result=[]
    for tick,f in enumerate(frames):
        boxes=[tuple(d["box"]) for d in f["detections"]]
        matches=tracker.step("clip",tick,[Detection(b) for b in boxes])
        result.append(dict(ms=f["ms"],detections=[
            dict(track=m.track,blocked=m.obstructed,box=box)
            for m,box in zip(matches,boxes,strict=True)]))
    return result


def publish(db,root,session,index,recorded):
    if (not re.fullmatch("[0-9a-f]{64}",session) or not permitted(db,root,session,index)
            or not media(root,index) or recorded["session"]!=session or recorded["index"]!=digest(index)):
        raise ValueError("Unavailable training sequence")
    from sequence_identity import project
    raw=db.execute("SELECT report FROM clip_runs WHERE session=?",(session,)).fetchone()
    if not raw:
        raise ValueError("Missing registered recording")
    run=json.loads(raw[0])
    frames=recorded["frames"]
    if (run.pop("checksum")!=digest(run) or run["session"]!=session or run["index"]!=digest(index)
            or run["model"]!=recorded["model"] or run["frames"]!=project(frames)
            or [f["ms"] for f in frames]!=[f["ms"] for f in index["frames"]]):
        raise ValueError("Unregistered decisions")
    found=events(anonymous(run["frames"]),index["size"])
    data=dict(session=session,hashes=[f["hash"] for f in index["frames"]],events=found)
    key="clip-events-"+digest(data)[:18]
    record=dict(id=key,title="Training clip review · "+index["day"],status="Candidate events",
                timestamp=recorded["timestamp"],revision=recorded["revision"],
                recipe="Scan anonymous boxes at five samples per second. No goat names or review edits enter event selection.",
                input=f'{len(frames)} samples. Links open the original review frame while the recording is retained.',
                result=f'{len(found)} candidate events. Movement can reflect detector jitter or a missed box.',
                decision="These suggestions do not mark a crossing or assign an identity.",
                next="Review the surrounding frames and include every visible goat.",clip_events=data)
    db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    return key,found


if __name__=="__main__":
    import sys
    from dashboard import ROOT,Store
    from exposure_review import checked
    from sequence_identity import read_index
    store=Store(ROOT/json.loads((ROOT/"config.json").read_text())["database"])
    data=checked(Path(sys.argv[1]))
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        key=data["session"]
        print(publish(db,store.path.parent,key,read_index(store,db,key),data))
