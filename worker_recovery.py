"""Replay faults inside an isolated simulated identity worker on a training clip."""
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from dashboard import ROOT, Store
from fit_guard import diagnostic
from private_identity import PrivateConsumer
from private_replay import RecordedClock,proposals,read_image,registered
from reader_trial import Feed
from recognition import digest
from regions import padded_box
from reviewed_dataset import save
from sequence_interruption import CUT,RESUME


def alter(mode,i,image,boxes,frozen,prior):
    if not CUT<=i<RESUME or mode=="control":
        return image,boxes
    if mode=="repeat":
        return frozen,prior
    if mode=="clock":
        picture=frozen.copy()
        picture.paste("white",(0,0,24*(i-CUT+1),30))
        return picture,prior
    if mode in ("jitter1","jitter3"):
        picture,items=alter("reencoded",i,image,boxes,frozen,prior)
        offset=int(mode[-1])*(i-CUT+1)
        moved=[]
        for item in items:
            x,y,r,b=item.box
            if r+offset>picture.width:
                raise ValueError("Box shift exceeds bounds")
            moved.append(SimpleNamespace(box=(x+offset,y,r+offset,b),score=item.score))
        return picture,moved
    if mode in ("region","motion","reencoded"):
        picture=image.copy()
        for item in prior:
            rect=padded_box(item.box,picture.size,.06)
            picture.paste(frozen.crop(rect),rect)
        if mode!="region":
            # Alternate a white and black patch away from the previous targets.
            w,h=picture.size
            for x in (w//12, 4*w//5):
                patch=(x,h//2,x+w//10,h//2+h//8)
                if all(patch[2]<=r[0] or patch[0]>=r[2] or patch[3]<=r[1] or patch[1]>=r[3]
                       for r in (padded_box(item.box,picture.size,.06) for item in prior)):
                    break
            else:
                raise ValueError("No safe patch location")
            picture.paste("white" if i%2 else "black",patch)
        if mode=="reencoded":
            from io import BytesIO
            from PIL import Image
            raw=BytesIO()
            picture.save(raw,format="JPEG",quality=(72,85,93)[i%3])
            with Image.open(raw) as decoded:
                picture=decoded.convert("RGB")
        return picture,prior
    raise ValueError("Unknown interruption")


def evaluate(rows):
    if len(rows)<RESUME+3 or not rows[CUT-1]["names"]:
        raise ValueError("Expected a visible pre-interruption identity")
    before=rows[CUT-1]["names"]
    first=next((i for i in range(CUT,RESUME) if not rows[i]["names"]),None)
    recovery=next((i for i in range(RESUME,len(rows)) if rows[i]["names"]==before),None)
    if first is None:
        recovery=None
    return dict(stale=sum(bool(r["names"]) for r in rows[CUT:RESUME]),
                named=sum(bool(r["names"]) for r in rows),
                resets=[i for i,r in enumerate(rows) if r["reason"]],
                first_blank=first,return_index=recovery,
                return_ms=rows[recovery]["ms"]-rows[RESUME]["ms"] if recovery is not None else None)


def run(store,path,check,rule,strict,movement=False,local=False,jitter=False):
    start=time.monotonic()
    key,samples,size,classify,model,source,verify=registered(store,path,check)
    if len(samples)<RESUME+3:
        raise ValueError("Incomplete recording")
    clock=RecordedClock()
    modes=(("control","motion","reencoded","fresh-control","fresh-motion","fresh-reencoded")
           if movement else ("control","repeat","clock","region"))
    if local:
        modes=("luma-control","luma-motion","luma-reencoded")
    if jitter:
        modes=("fixed-control","luma-control","luma-jitter1","fixed-jitter1","luma-jitter3","fixed-jitter3")
    def guard(mode):
        if mode.startswith("fixed-"):
            return "fixed"
        if mode.startswith("luma-"):
            return "luma"
        return mode.startswith("fresh-")
    workers={mode:PrivateConsumer(Feed(),classify,rule=rule,clock=clock,near_freeze=strict,
                                  fresh=guard(mode)) for mode in modes}
    histories={k:[] for k in workers}
    frozen=prior=None
    try:
        for i,sample in enumerate(samples):
            check()
            clock.ms=sample["ms"]
            image=read_image(store,key,i)
            boxes=proposals(sample,size)
            if i==CUT-1:
                frozen,prior=image,boxes
            for mode,w in workers.items():
                picture,items=alter(mode.split("-")[-1],i,image,boxes,frozen,prior)
                now=clock.monotonic()
                w.checked=now
                w.feed.accept(SimpleNamespace(to_image=lambda p=picture:p),now,now)
                old=w.epoch
                w.process(SimpleNamespace(detect=lambda *a,**kw:items))
                packet=json.loads(w.mailbox.read())
                if packet["simulated"] is not True or packet["frame_ms"]!=clock.ms:
                    raise ValueError("Invalid simulated frame")
                reason=w.records[-1].get("interruption")
                if reason and (packet["tracks"] or w.epoch==old or packet["seq"]!=0):
                    raise ValueError("Interruption retained evidence")
                histories[mode].append(dict(ms=clock.ms,reason=reason,
                    repeated=len(getattr(w.names,"repeated",())),
                    names=sorted(t["name"] for t in packet["tracks"])))
    finally:
        for w in workers.values():
            w.invalidate()
    verify()
    metrics={k:evaluate(v) for k,v in histories.items()}
    for k in metrics:
        if k.endswith("control"):
            metrics[k].pop("stale")
    report=dict(source=source,model=model,rule=rule,strict=strict,metrics=metrics,frames=histories,
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=time.monotonic()-start,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    checksum=digest(report)
    save(path.parent/("worker-recovery-"+checksum[:16]+".json"),report|dict(checksum=checksum))
    print(checksum[:16],report["elapsed_s"],metrics)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("--rule",choices=("ridge","agreement"),default="agreement")
    parser.add_argument("--strict",action="store_true")
    variants=parser.add_mutually_exclusive_group()
    variants.add_argument("--jitter",action="store_true")
    variants.add_argument("--movement",action="store_true")
    variants.add_argument("--luma",action="store_true",help="Run the local luminance comparison")
    args=parser.parse_args()
    with diagnostic(True) as check:
        config=json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.path,check,args.rule,args.strict,args.movement,args.luma,args.jitter)
