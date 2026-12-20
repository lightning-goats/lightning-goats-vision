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
    if mode=="region":
        picture=image.copy()
        for item in prior:
            rect=padded_box(item.box,picture.size,.06)
            picture.paste(frozen.crop(rect),rect)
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


def run(store,path,check,rule,strict):
    start=time.monotonic()
    key,samples,size,classify,model,source,verify=registered(store,path,check)
    if len(samples)<RESUME+3:
        raise ValueError("Incomplete recording")
    clock=RecordedClock()
    workers={mode:PrivateConsumer(Feed(),classify,rule=rule,clock=clock,near_freeze=strict)
             for mode in ("control","repeat","clock","region")}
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
                picture,items=alter(mode,i,image,boxes,frozen,prior)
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
                    names=sorted(t["name"] for t in packet["tracks"])))
    finally:
        for w in workers.values():
            w.invalidate()
    verify()
    metrics={k:evaluate(v) for k,v in histories.items()}
    metrics["control"].pop("stale")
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
    args=parser.parse_args()
    with diagnostic(True) as check:
        config=json.loads((ROOT/"config.json").read_text())
        run(Store(ROOT/config["database"],config),args.path,check,args.rule,args.strict)
