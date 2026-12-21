"""Build a bounded, video-only review index for an assigned training session."""
from clip_timing import aligned
import argparse
from datetime import datetime,UTC
from hashlib import sha256,file_digest
from io import BytesIO
import json
from pathlib import Path

from clip_review import MAX_FRAME,eligible
from clip_store import available,calendar,LIMIT,PATTERN
from crop_queue import DEFAULT_RESERVE
from dashboard import ROOT,Store
from fit_guard import diagnostic
from instar import save
from pascal_probe import check_headroom,telemetry


def pack(images,*,motion=None):
    data=bytearray()
    frames=[]
    for i,(ms,image) in enumerate(images):
        if not aligned(i,ms) or i>=30 or image.size!=(960,540):
            raise ValueError("Misaligned frame")
        buf=BytesIO()
        image.save(buf,"JPEG",quality=84)
        raw=buf.getvalue()
        if len(raw)>MAX_FRAME or len(data)+len(raw)>LIMIT:
            raise ValueError("Frame exceeds budget")
        frames.append(dict(ms=ms,offset=len(data),bytes=len(raw),hash=sha256(raw).hexdigest()))
        if motion is not None:
            from PIL import Image
            with Image.open(BytesIO(raw),formats=["JPEG"]) as preview:
                motion.observe(ms,preview)
        data.extend(raw)
    if len(frames)<12:
        raise ValueError("Insufficient sequence")
    return data,frames


def extract(stream,size,check):
    import av
    from av.codec.hwaccel import HWAccel
    check_headroom(telemetry())
    with av.open(stream,format="matroska",options={"protocol_whitelist":"file"},
                 hwaccel=HWAccel("cuda",allow_software_fallback=False)) as video:
        codec=video.streams.video[0].codec_context
        codec.thread_count=1
        index=0
        for n,f in enumerate(video.decode(video=0)):
            if n%12==0:
                check()
            if n%60==0:
                check_headroom(telemetry())
            if not codec.is_hwaccel or n>=300 or f.time is None or [f.width,f.height]!=size:
                raise ValueError("Invalid clip geometry or decoder")
            ms=round(f.time*1000)
            if ms>=99+200*index:
                yield ms,f.to_image(width=960,height=540)
                index+=1
                if index==30:
                    return


def register(store,key,day,size,images,check):
    root=store.path.parent
    reserve=store.config.get("reserve_bytes",DEFAULT_RESERVE)
    def verify(db):
        if not eligible(db,key) or not db.execute("SELECT 1 FROM dataset_roles WHERE kind='day' AND identifier=? AND split='train'",(day,)).fetchone():
            raise ValueError("Training recording required")
        if json.loads((root/"recording-days.json").read_text()).get(day)!="train":
            raise ValueError("Date changed")
    with store.connect() as db:
        verify(db)
    from boundary_motion import BoundaryMotion,publish
    motion=BoundaryMotion()
    data,frames=pack(images,motion=motion)
    check()
    now=datetime.now(UTC)
    folder=available(root,reserve,now.timestamp())
    stamp=now.strftime("%Y%m%dT%H%M%S%fZ")
    name=f"review-{stamp}-{sha256(data).hexdigest()}.frames"
    record=dict(day=day,size=size,file=name,frames=frames)
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        verify(db)
        old=db.execute("SELECT manifest FROM clip_index WHERE session=?",(key,)).fetchone()
        if old:
            prior=json.loads(old[0])
            if any(prior[k]!=record[k] for k in ("size","day","frames")):
                raise ValueError("Cannot replace existing review frames")
            if (folder/prior["file"]).exists():
                raise ValueError("Already indexed")
        save(folder/name,data)
        db.execute("INSERT OR REPLACE INTO clip_index VALUES (?,?)",(key,json.dumps(record)))
        publish(db,key,record,motion,"boundary-v1",now.isoformat())
    print(len(frames),len(data))


def prepare(store,path,check):
    root=store.path.parent
    recordings=root/"recordings"
    managed=path.parent.resolve()==recordings.resolve()/"sequences"
    if (path.suffix!=".mkv" or path.stat().st_size>LIMIT or
            (not managed and path.parent.resolve()!=recordings.resolve())):
        raise ValueError("Only approved training recordings")
    with path.open("rb") as stream:
        key=file_digest(stream,"sha256").hexdigest()
        stream.seek(0)
        if managed:
            match=PATTERN.fullmatch(path.name)
            if not match or match[2]!=key or path.is_symlink():
                raise ValueError("Changed clip")
            instant=datetime.strptime(match[1],"%Y%m%dT%H%M%S%fZ").replace(tzinfo=UTC)
            day=calendar(root,instant)[1]
            size=[1280,720]
        else:
            with store.connect() as db:
                dates={calendar(root,datetime.fromisoformat(r[0]))[1] for r in db.execute(
                    """SELECT json_extract(provenance,'$.captured_utc') FROM crops
                       WHERE json_extract(provenance,'$.session')=? AND revision>0""",(key,))}
            if len(dates)!=1:
                raise ValueError("Missing reviewed training date")
            day=dates.pop()
            size=[1920,1080]
        register(store,key,day,size,extract(stream,size,check),check)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording",type=Path)
    args=parser.parse_args()
    config=json.loads((ROOT/"config.json").read_text())
    with diagnostic(True) as check:
        prepare(Store(ROOT/config["database"],config),args.recording,check)
