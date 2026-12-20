"""Guarded CUDA comparison on a fixed rear-gate window in one training clip."""
from datetime import UTC,datetime
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from clip_review import frame,permitted,validate
from dashboard import ROOT,Store
from detector_audit import match
from recognition import digest
from reviewed_dataset import save

GATE=(440,80,700,280)
SAMPLES=(2,7,12)


def views(image):
    from PIL import ImageOps
    if image.size!=(960,540):
        raise ValueError("Unexpected review geometry")
    crop=image.crop(GATE)
    return dict(full=image,gate=crop,contrast=ImageOps.autocontrast(crop,cutoff=2,preserve_tone=True))


def restore(box,mode):
    x,y,r,b=box
    if mode=="full":
        return [2*v for v in box]
    l,t,u,v=GATE
    if not 0<x<r<u-l or not 0<y<b<v-t:
        return None
    return [2*(l+x),2*(t+y),2*(l+r),2*(t+b)]


def evaluate(targets,rows):
    from regions import iou
    out={}
    for scenario in ("conservative","inclusive"):
        required=[t["box"] for t in targets if scenario=="inclusive" or not t["uncertain"]]
        base=[p for p in rows["full"] if p["score"]>=.4]
        assigned=match(required,base)
        missed=[i for i in range(len(required)) if i not in assigned]
        results={}
        for mode in ("gate","contrast"):
            for threshold in (.4,.2):
                keep=[p for p in rows[mode] if p["score"]>=threshold and
                      all(iou(p["box"],q["box"])<.45 for q in base)]
                hits=match([required[i] for i in missed],keep)
                results[mode+str(threshold)]=dict(added=[missed[i] for i in hits],extra=len(keep)-len(hits))
        out[scenario]=dict(targets=len(required),baseline=sorted(assigned),extra=len(base)-len(assigned),
                           comparisons=results)
    return out


def selected(store,notes):
    key=notes["session"]
    with store.connect() as db:
        row=db.execute("SELECT manifest FROM clip_index WHERE session=?",(key,)).fetchone()
        if not row:
            raise ValueError("Missing clip")
        index=json.loads(row[0])
        if (not permitted(db,store.path.parent,key,index) or index["size"]!=[1920,1080]
                or len(index["frames"])!=18 or len(notes["frames"])!=18):
            raise ValueError("Expected training platform recording")
    for i in SAMPLES:
        sample=notes["frames"][i]
        f=index["frames"][i]
        if sample["hash"]!=f["hash"] or sample["ms"]!=f["ms"] or f["ms"]!=100+200*i:
            raise ValueError("Changed training frame")
        for target in sample["targets"]:
            if type(target["uncertain"]) is not bool:
                raise ValueError("Missing visibility")
        validate([dict(name=t["name"],box=t["box"]) for t in sample["targets"]],1920,1080)
    return digest(index)


def run(store,notes):
    from broadcast_window import public_stats
    from fit_guard import healthy,timer_gap
    from profile_trial import available
    from snapshot_review import SnapshotGuard
    from vision_control import OverlayGate
    from PIL import Image
    start=time.monotonic()
    index=selected(store,notes)
    guard=SnapshotGuard()
    gate=OverlayGate()
    def check():
        available()
        if (not gate.allows_output() or not timer_gap() or time.monotonic()-start>75
                or not healthy(public_stats(store.path.parent/"obs-counters.json"))):
            raise RuntimeError("Training clip probe deferred")
    def guarded():
        check()
        guard()
        check()
    guarded()
    from detection import Detector,MEGADETECTOR
    detector=Detector(ROOT/"local/models/mdv6.onnx",snapshot_guard=guarded)
    if detector.checksum!=MEGADETECTOR:
        raise ValueError("Wrong detector")
    results=[]
    for i in SAMPLES:
        check()
        with Image.open(BytesIO(frame(store,notes["session"],i,image=True)),formats=["JPEG"]) as raw:
            images=views(raw.convert("RGB"))
        rows={}
        rejected={}
        times={}
        for mode,picture in images.items():
            proposals=detector.detect(picture,threshold=.2)
            check()
            rows[mode]=[dict(box=box,score=p.score) for p in proposals if (box:=restore(p.box,mode))]
            rejected[mode]=len(proposals)-len(rows[mode])
            times[mode]=detector.forward_ms
        results.append(dict(frame=i,rows=rows,rejected=rejected,forward_ms=times,
                            scores=evaluate(notes["frames"][i]["targets"],rows)))
    if selected(store,notes)!=index:
        raise ValueError("Changed clip")
    guarded()
    return dict(index=index,notes=digest(notes),model=detector.checksum,trace=detector.trace,
                elapsed_s=time.monotonic()-start,gate=GATE,results=results,
                timestamp=datetime.now(UTC).isoformat(),revision=subprocess.check_output(
                    ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())


if __name__=="__main__":
    import argparse
    from fit_guard import reserve_reader
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notes",type=Path)
    parser.add_argument("checksum")
    args=parser.parse_args()
    notes=json.loads(args.notes.read_text())
    if digest(notes)!=args.checksum:
        raise ValueError("Unexpected inputs")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    with reserve_reader(store.path.parent) as acquired:
        if not acquired:
            raise SystemExit("Reader in use")
        report=run(store,notes)
    checksum=digest(report)
    save(store.path.parent/("clip-rear-"+checksum[:16]+".json"),report|dict(checksum=checksum))
    print(checksum[:16],report["elapsed_s"],report["trace"])
    for r in report["results"]:
        print(r["frame"],r["scores"]["conservative"],r["rejected"])
