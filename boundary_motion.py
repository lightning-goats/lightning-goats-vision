"""Look for sustained changes at the picture boundary while packing training clips."""
from clip_timing import aligned
from io import BytesIO
import json

from clip_review import frame
from recognition import digest


class BoundaryMotion:
    def __init__(self):
        self.previous=None
        self.previous_ms=None
        self.active={}
        self.events=[]
        self.count=0

    def observe(self,ms,image):
        from PIL import Image,ImageChops,ImageStat
        i=self.count
        if not aligned(i,ms) or i>=30 or image.size!=(960,540):
            raise ValueError("Unaligned preview")
        self.count+=1
        now=image.convert("L").resize((160,90),Image.Resampling.BOX)
        old,self.previous=self.previous,now
        prior_ms=self.previous_ms
        self.previous_ms=ms
        if old is None:
            return
        shift=ImageStat.Stat(now).median[0]-ImageStat.Stat(old).median[0]
        diff=ImageChops.difference(now,old.point(lambda v:v+shift))
        if abs(shift)>48 or sum(diff.histogram()[24:])>=.25*160*90:
            self.active.clear()
            return
        # Ignore corner clocks. Require local motion close to the edge
        # across two consecutive frame differences on the same side.
        for side,box in {"left":(0,10,6,80),"right":(154,10,160,80),
                         "top":(30,0,130,6),"bottom":(30,84,130,90)}.items():
            strip=diff.crop(box)
            if side in ("top","bottom"):
                strip=strip.transpose(Image.Transpose.TRANSPOSE)
            pixels=strip.tobytes()
            yset={y for y in range(strip.height) if sum(v>=24 for v in pixels[y*6:y*6+6])>=2}
            centers={y for y in yset if sum(abs(k-y)<=4 for k in yset)>=5}
            previous,held=self.active.get(side,(set(),False))
            joined=any(abs(y-z)<=6 for y in centers for z in previous)
            if joined and not held:
                self.events.append(dict(kind="motion_"+side,frame=i-1,ms=prior_ms))
            self.active[side]=centers,joined


def publish(db,key,index,motion,revision,timestamp):
    if len(index["frames"])!=motion.count or not 12<=motion.count<=30:
        raise ValueError("Missing samples")
    data=dict(session=key,hashes=[f["hash"] for f in index["frames"]],events=motion.events)
    ident="clip-motion-"+digest(data)[:18]
    record=dict(id=ident,title="Boundary motion · "+index["day"],timestamp=timestamp,revision=revision,
                status="Training review",recipe="Compare adjacent thumbnails at 5 Hz. Ignore corners and widespread changes.",
                input=f"{motion.count} frames. No detections, names or previous edits were used.",
                result=f"{len(motion.events)} candidate movements near the image boundary.",
                decision="Shadows and camera motion can trigger these links. Quiet frames may still contain goats.",
                next="Inspect adjacent frames before marking movement or a crossing.",clip_events=data)
    db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(ident,json.dumps(record)))
    return ident


def replay(store,session,check):
    from datetime import datetime,UTC
    from PIL import Image
    from sequence_identity import read_index
    with store.connect() as db:
        index=read_index(store,db,session)
    motion=BoundaryMotion()
    for i,f in enumerate(index["frames"]):
        check()
        raw=frame(store,session,i,image=True)
        with Image.open(BytesIO(raw),formats=["JPEG"]) as image:
            motion.observe(f["ms"],image)
    check()
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if read_index(store,db,session)!=index:
            raise ValueError("Changed source")
        return publish(db,session,index,motion,"boundary-v1",datetime.now(UTC).isoformat()),motion.events


if __name__=="__main__":
    from dashboard import ROOT,Store
    from fit_guard import diagnostic
    from pathlib import Path
    import sys
    from exposure_review import checked
    with diagnostic(True) as check:
        store=Store(ROOT/json.loads((ROOT/"config.json").read_text())["database"])
        print(replay(store,checked(Path(sys.argv[1]))["session"],check))
