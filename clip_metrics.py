"""Pair saved training annotations with independently frozen 5 Hz replay output."""
from clip_timing import aligned
from collections import Counter
import json

from clip_review import permitted,validate
from display_audit import assign,evaluate,STEP
from recognition import NAMES,digest


def normalized(box,size):
    return [v/d for v,d in zip(box,size*2,strict=True)]


def score(session,manifest,edits,run):
    if run["index"]!=digest(manifest) or run["session"]!=session:
        raise ValueError("Changed frame index")
    size=manifest["size"]
    frames=[]
    matched=Counter()
    breakdown={kind:dict(visible=0,missed=0,withheld=0,named=0)
               for kind in ("identifiable","unresolved")}
    gaps=[]
    conditions={}
    # Condition groups overlap. Keep unmatched tags in the overall evaluation.
    def group(key):
        return conditions.setdefault(key,dict(visible=0,missed=0,withheld=0,correct=0,wrong=0,
                                              unresolved_named=0,frames=[]))
    for i,(edit,frame,pred) in enumerate(zip(edits,manifest["frames"],run["frames"],strict=True)):
        if (edit["frame"]!=i or edit["revision"]<1 or type(edit["crossing"]) is not bool
                or pred["ms"]!=frame["ms"] or not aligned(i,frame["ms"])):
            raise ValueError("Unaligned sample")
        validate(edit["boxes"],*size)
        animals=[dict(name=x["name"] if x["name"] in NAMES else None,
                      identifiable=x["name"] in NAMES,box=normalized(x["box"],size)) for x in edit["boxes"]]
        detections=[dict(box=normalized(x["box"],size),name=x["name"]) for x in pred["detections"]]
        tags=[x for x in detections if x["name"] is not None]
        pairs=assign(animals,detections)
        hits=sum(j is not None for j in pairs)
        for animal,j,target in zip(animals,pairs,edit["boxes"],strict=True):
            kind="identifiable" if animal["identifiable"] else "unresolved"
            state="missed" if j is None else "withheld" if detections[j]["name"] is None else "named"
            breakdown[kind]["visible"]+=1
            breakdown[kind][state]+=1
            motion=target.get("motion","unsure")
            visibility=target.get("visibility","unsure")
            keys=["motion_"+motion,"visibility_"+visibility]
            if motion!="unsure" and visibility=="clear":
                keys.append("clear_"+motion)
            outcome=state
            if state=="named":
                outcome=("unresolved_named" if not animal["identifiable"] else
                         "correct" if detections[j]["name"]==animal["name"] else "wrong")
            for key in keys:
                counts=group(key)
                counts["visible"]+=1
                counts[outcome]+=1
                if not counts["frames"] or counts["frames"][-1]!=i:
                    counts["frames"].append(i)
            if state!="named":
                gaps.append(dict(ms=i*STEP,name=animal["name"],state=state))
        matched.update(hits=hits,misses=len(animals)-hits,extra=len(detections)-hits)
        frames.append(dict(ms=i*STEP,crossing=edit["crossing"],animals=animals,tags=tags))
    result=evaluate(dict(scope="training",step_ms=STEP,encounters=[
        dict(session=session,day=manifest["day"],encounter="clip",frames=frames)]))
    result.update(conditions=conditions,breakdown=breakdown,gaps=gaps,detections=dict(matched),review_digest=digest(edits),run_digest=digest(run))
    return result


def latest_edits(db,session):
    edits={}
    for i,rev,boxes,cross in db.execute("""SELECT e.frame,e.revision,e.boxes,c.crossing FROM clip_edits e
        LEFT JOIN clip_crossings c USING(session,frame,revision)
        WHERE e.session=? AND e.revision=(SELECT MAX(revision) FROM clip_edits
        WHERE session=e.session AND frame=e.frame)""",(session,)):
        if cross is not None:
            edits[i]=dict(frame=i,revision=rev,boxes=json.loads(boxes),crossing=bool(cross))
    return edits


def current(store,session):
    with store.connect() as db:
        db.execute("BEGIN")
        row=db.execute("SELECT manifest FROM clip_index WHERE session=?",(session,)).fetchone()
        if not row or not permitted(db,store.path.parent,session,json.loads(row[0])):
            raise ValueError("No training clip")
        m=json.loads(row[0])
        run=db.execute("SELECT report FROM clip_runs WHERE session=?",(session,)).fetchone()
        edits=latest_edits(db,session)
        pending=[i for i in range(len(m["frames"])) if i not in edits]
        info=dict(pending=pending,total=len(m["frames"]),has_run=bool(run))
        if pending or not run:
            return info
        data=json.loads(run[0])
        if data.pop("checksum")!=digest(data):
            raise ValueError("Changed predictions")
        ordered=[edits[i] for i in range(info["total"])]
    try:
        return info|dict(metrics=score(session,m,ordered,data))
    except ValueError as error:
        if "Ambiguous spatial assignment" in str(error):
            return info|dict(ambiguous=True)
        raise


def platform(store,trace,anchors,report):
    from platform_review import project
    from motion_audit import compare
    view=project(report)
    if report["source"]!=digest([trace,anchors]):
        raise ValueError("Wrong recording")
    ids=compare(trace,anchors)["observed"]["motion"]["sequence"]
    session=trace["source"]
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row=db.execute("SELECT manifest FROM clip_index WHERE session=?",(session,)).fetchone()
        if not row or not permitted(db,store.path.parent,session,json.loads(row[0])):
            raise ValueError("Training recording required")
        m=json.loads(row[0])
        if m["size"]!=trace.get("frame_size",[1920,1080]):
            raise ValueError("Wrong resolution")
        frames=[]
        for f,t,k,r in zip(m["frames"],trace["frames"],ids,view["results"]["ridge"]["rows"],strict=True):
            if (round(t["timestamp"]*1000)!=f["ms"] or f["ms"]!=r[0] or k!=r[1]
                    or len(t["items"])!=int(k is not None) or (k is None and r[3])):
                raise ValueError("Wrong observation")
            frames.append(dict(ms=f["ms"],detections=[dict(box=p["box"],name=r[3]) for p in t["items"]]))
        run=dict(session=session,index=digest(m),frames=frames,model=report["model"],source=report["checksum"])
        saved=json.dumps(run|dict(checksum=digest(run)),sort_keys=True)
        db.execute("INSERT OR IGNORE INTO clip_runs VALUES (?,?)",(session,saved))
        if db.execute("SELECT report FROM clip_runs WHERE session=?",(session,)).fetchone()[0]!=saved:
            raise ValueError("Existing run differs")
    return run


if __name__=="__main__":
    import argparse
    from pathlib import Path
    from dashboard import ROOT,Store
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("trace","anchors","report"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    trace,anchors,report=[json.loads(p.read_text()) for p in (args.trace,args.anchors,args.report)]
    platform(store,trace,anchors,report)
    print(json.dumps(current(store,trace["source"])))
