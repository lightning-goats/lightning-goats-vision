"""Loop recorded training decisions as simulated metadata on a private clock."""
from clip_timing import aligned
from bisect import bisect_right
import json
import sqlite3

from clip_review import permitted
from recognition import digest
from sequence_identity import project


def load(path,root, *, with_frames=False):
    if path.stat().st_size>512*1024:
        raise ValueError("Oversized sequence")
    data=json.loads(path.read_text())
    if data.pop("checksum")!=digest(data):
        raise ValueError("Changed sequence")
    key=data["session"]
    config=json.loads((root/"config.json").read_text())
    dbpath=root/config["database"]
    db=sqlite3.connect(dbpath.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        db.execute("BEGIN")
        row=db.execute("""SELECT manifest,report FROM clip_index JOIN clip_runs USING(session)
                          WHERE session=?""",(key,)).fetchone()
        if not row:
            raise ValueError("Missing replay")
        index,run=map(json.loads,row)
        if not permitted(db,dbpath.parent,key,index):
            raise ValueError("Training scope required")
    finally:
        db.close()
    if (run.pop("checksum")!=digest(run) or key!=run["session"] or data["model"]!=run["model"]
            or digest(index)!=run["index"] or run["index"]!=data["index"]
            or project(data["frames"])!=run["frames"]):
        raise ValueError("Unregistered decisions")
    rows = timeline(index,data["frames"])
    return (key, rows, data["frames"]) if with_frames else rows


def timeline(index,frames):
    from overlay import real_packet
    w,h=index["size"]
    if (w,h) not in ((1920,1080),(1280,720)) or not 12<=len(frames)<=30:
        raise ValueError("Unexpected sequence format")
    rows=[]
    zero=frames[0]["ms"]
    for i,(sample,f) in enumerate(zip(index["frames"],frames,strict=True)):
        if (type(f["ms"]) is not int or f["ms"]!=sample["ms"]
                or not aligned(i,f["ms"])):
            raise ValueError("Frame timing changed")
        tracks=[]
        for d in f["detections"]:
            if d["name"] is None:
                continue
            if d["blocked"] is not False or type(d["track"]) is not int:
                raise ValueError("Invalid identity evidence")
            x,y,r,b=d["box"]
            tracks.append(dict(id=str(d["track"]),name=d["name"],box=[x/w,y/h,(r-x)/w,(b-y)/h]))
        rows.append((f["ms"]-zero,tracks))
    rows.append((rows[-1][0]+200,[]))
    for t,_ in rows:
        check=packet(rows,"test",0,t)
        if not real_packet(check|dict(simulated=False)):
            raise ValueError("Invalid replay packet")
    return rows


def next_delay(rows,start,elapsed_ms,body):
    """Wait for the next source timestamp, accounting for time spent sending this packet."""
    if not body:
        return .1
    last=json.loads(body)
    i=last["seq"]+1
    offset=rows[i][0] if i<len(rows) else rows[-1][0]+400
    remaining=last["epoch_ms"]-start+offset-elapsed_ms
    return max(.001,min(.1,remaining/1000))


def packet(rows,epoch,start,elapsed_ms):
    cycle,offset=divmod(elapsed_ms,rows[-1][0]+400)
    seq=bisect_right(rows,offset,key=lambda row:row[0])-1
    delta,tracks=rows[seq]
    origin=start+elapsed_ms-offset
    stamp=origin+delta
    return dict(version=1,simulated=True,epoch=epoch+"-"+str(cycle),epoch_ms=origin,
                seq=seq,frame_ms=stamp,expires_ms=stamp+650,tracks=tracks,reserved=[])
