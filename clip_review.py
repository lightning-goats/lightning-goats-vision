"""Bounded, same-origin frame reads and append-only annotations for training sequences."""
from datetime import datetime,UTC
from hashlib import sha256
import json
import re
import time

from recognition import NAMES

SCHEMA = """
CREATE TABLE IF NOT EXISTS clip_trials(session TEXT PRIMARY KEY, report TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS clip_runs(session TEXT PRIMARY KEY, report TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS clip_crossings(session TEXT, frame INTEGER, revision INTEGER,
    crossing INTEGER NOT NULL, PRIMARY KEY(session,frame,revision));
CREATE TABLE IF NOT EXISTS clip_index(session TEXT PRIMARY KEY, manifest TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS clip_edits(session TEXT, frame INTEGER, revision INTEGER,
    boxes TEXT NOT NULL, updated TEXT NOT NULL, PRIMARY KEY(session,frame,revision));
"""
MAX_FRAME=256*1024


def eligible(db,session):
    return db.execute("SELECT 1 FROM dataset_roles WHERE kind='session' AND identifier=? AND split='train'",
                      (session,)).fetchone() is not None


def permitted(db,root,session,manifest):
    day=manifest["day"]
    if not eligible(db,session) or not db.execute(
            "SELECT 1 FROM dataset_roles WHERE kind='day' AND identifier=? AND split='train'",(day,)).fetchone():
        return False
    return json.loads((root/"recording-days.json").read_text()).get(day)=="train"


def media(root,manifest):
    from clip_store import AGE,LIMIT,PACK
    folder=root/"recordings"/"sequences"
    name=manifest["file"]
    if not PACK.fullmatch(name) or folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("Invalid frame file")
    path=folder/name
    if path.is_symlink() or not path.is_file():
        return None
    info=path.stat()
    if not 0<info.st_size<=LIMIT or time.time()-info.st_mtime>=AGE:
        return None
    return path


def listing(store):
    result=[]
    with store.connect() as db:
        for session,raw in db.execute("SELECT session,manifest FROM clip_index ORDER BY rowid DESC"):
            m=json.loads(raw)
            if permitted(db,store.path.parent,session,m) and media(store.path.parent,m):
                reviewed=db.execute("SELECT count(DISTINCT frame) FROM clip_edits WHERE session=?",(session,)).fetchone()[0]
                result.append(dict(session=session,day=m["day"],frames=len(m["frames"]),reviewed=reviewed))
            if len(result)>=30:
                break
    return result


def validate(boxes,w,h):
    if not isinstance(boxes,list) or len(boxes)>8:
        raise ValueError("Invalid boxes")
    named=set()
    for item in boxes:
        if (not isinstance(item,dict) or set(item)-{"motion","visibility"}!={"box","name"}
                or item.get("motion","unsure") not in ("still","moving","unsure")
                or item.get("visibility","unsure") not in ("clear","occluded","unsure")
                or not isinstance(item["box"],list)):
            raise ValueError("Invalid target")
        name=item["name"]
        x,y,r,b=item["box"]
        if (not all(type(v) is int for v in item["box"]) or not (0<=x<r<=w and 0<=y<b<=h)
                or min(r-x,b-y)<4 or name not in (*NAMES,"Unknown","Defer") or name in named):
            raise ValueError("Invalid annotation")
        if name in NAMES:
            named.add(name)


def frame(store,session,index,*,image=False,edit=None):
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE" if edit is not None else "BEGIN")
        row=db.execute("SELECT manifest FROM clip_index WHERE session=?",(session,)).fetchone()
        if not row or not permitted(db,store.path.parent,session,json.loads(row[0])):
            raise ValueError("Unavailable recording")
        m=json.loads(row[0])
        path=media(store.path.parent,m)
        if not path or not 0<=index<len(m["frames"]):
            raise ValueError("Unavailable frame")
        f=m["frames"][index]
        if image or edit is not None:
            if not 0<f["bytes"]<=MAX_FRAME:
                raise ValueError("Invalid size")
            with path.open("rb") as stream:
                stream.seek(f["offset"])
                raw=stream.read(f["bytes"])
            if sha256(raw).hexdigest()!=f["hash"]:
                raise ValueError("Changed frame")
            if image:
                return raw
        current=db.execute("""SELECT revision,boxes,updated FROM clip_edits WHERE session=? AND frame=?
                              ORDER BY revision DESC LIMIT 1""",(session,index)).fetchone()
        revision,boxes,updated=current or (0,"[]",None)
        status=200
        w,h=m["size"]
        if edit is not None:
            if (not isinstance(edit,dict) or set(edit)-{"crossing"}!={"revision","boxes","hash"}
                    or ("crossing" in edit and type(edit["crossing"]) is not bool)
                    or type(edit["revision"]) is not int or edit["hash"]!=f["hash"]):
                raise ValueError("Invalid request")
            validate(edit["boxes"],w,h)
            if revision!=edit["revision"]:
                status=409
            else:
                revision+=1
                boxes=json.dumps(edit["boxes"])
                updated=datetime.now(UTC).isoformat()
                db.execute("INSERT INTO clip_edits VALUES (?,?,?,?,?)",(session,index,revision,boxes,updated))
                if "crossing" in edit:
                    db.execute("INSERT INTO clip_crossings VALUES (?,?,?,?)",(session,index,revision,edit["crossing"]))
        marked=db.execute("SELECT crossing FROM clip_crossings WHERE session=? AND frame=? AND revision=?",
                          (session,index,revision)).fetchone()
        return status,dict(crossing=bool(marked[0]) if marked else None,frame=index,ms=f["ms"],hash=f["hash"],size=m["size"],revision=revision,
                           updated=updated,boxes=json.loads(boxes))


def playback(store):
    """Only expose frozen predictions on currently available training frames."""
    from recognition import digest
    from clip_timing import aligned
    results=[]
    with store.connect() as db:
        db.execute("BEGIN")
        for key,raw,record,trial in db.execute("""SELECT session,manifest,r.report,r.trial
                FROM clip_index JOIN (
                    SELECT session,report,0 AS trial FROM clip_runs
                    UNION ALL SELECT session,report,1 FROM clip_trials
                ) r USING(session) ORDER BY r.trial,clip_index.rowid DESC"""):
            m=json.loads(raw)
            if not permitted(db,store.path.parent,key,m) or not media(store.path.parent,m):
                continue
            run=json.loads(record)
            if (run.pop("checksum")!=digest(run) or run["session"]!=key or run["index"]!=digest(m)
                    or not 12<=len(m["frames"])<=30):
                raise ValueError("Invalid prediction source")
            frames=[]
            for i,(sample,pred) in enumerate(zip(m["frames"],run["frames"],strict=True)):
                if sample["ms"]!=pred["ms"] or not aligned(i,sample["ms"]):
                    raise ValueError("Prediction timing changed")
                detections=[]
                for d in pred["detections"]:
                    if d["name"] is not None and d["name"] not in NAMES:
                        raise ValueError("Invalid predicted identity")
                    validate([dict(name=d["name"] or "Unknown",box=d["box"])],*m["size"])
                    detections.append(dict(name=d["name"],box=d["box"]))
                frames.append(dict(ms=sample["ms"],detections=detections))
            results.append(dict(day=m["day"],session=key,size=m["size"],frames=frames,
                                trial="left" if trial else None))
    return results


def dispatch(store,method,path,body):
    from dashboard import json_response
    try:
        if path=="/api/clips/playback" and method=="GET":
            return json_response(200,playback(store))
        if path=="/api/clips" and method=="GET":
            return json_response(200,listing(store))
        score_path=re.fullmatch(r"/api/clips/([0-9a-f]{64})/metrics",path)
        if score_path and method=="GET":
            from clip_metrics import current
            return json_response(200,current(store,score_path[1]))
        match=re.fullmatch(r"/api/clips/([0-9a-f]{64})/([0-9]{1,2})(/image)?",path)
        if not match or method not in ("GET","POST"):
            raise ValueError("Unknown path")
        key,index=match[1],int(match[2])
        if match[3]:
            if method!="GET":
                raise ValueError("Images are read only")
            return 200,"image/jpeg",frame(store,key,index,image=True)
        edit=json.loads(body) if method=="POST" else None
        if method=="POST" and not isinstance(edit,dict):
            raise ValueError("Missing edit")
        return json_response(*frame(store,key,index,edit=edit))
    except (ValueError,TypeError,OSError,KeyError):
        return json_response(400,{"error":"Invalid edit or unavailable training frame"})
