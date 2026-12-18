"""Compare a fixed lower pen crop with its reflection on anonymous training targets."""
import argparse
from contextlib import closing
from datetime import datetime, UTC
import json
from pathlib import Path
import sqlite3

from dashboard import ROOT
from detector_audit import match
from recognition import digest
from regions import suppress
from view_evidence import verified_views

REGION = (160,144,1120,720)


def source(box, reflected):
    x,y,u,v = box
    left,top,right,bottom = REGION
    if not (0<=x<u<=right-left and 0<=y<v<=bottom-top):
        raise ValueError("Prediction outside selected area")
    if reflected:
        return [right-u,y+top,right-x,v+top]
    return [left+x,y+top,left+u,v+top]


def assignments(targets, proposals):
    strong = [p for p in proposals if p["score"]>=.4]
    weak = [p for p in proposals if .2<=p["score"]<.4]
    first = match(targets,strong)
    rest = [k for k in range(len(targets)) if k not in first]
    additional = match([targets[i] for i in rest],weak)
    return dict(strong=sorted(first),added=sorted(rest[i] for i in additional))


def tone_table(mode):
    """Monotone fixed curves. Both preserve black and white."""
    if mode == "sqrt":
        curve = [round((x*255)**.5) for x in range(256)]
    elif mode == "shadow":
        # Lift the darkest third and compress the upper two thirds.
        curve = [2*x if x<=85 else 170+round((x-85)/2) for x in range(256)]
    else:
        raise ValueError("Unknown curve")
    return curve*3


def variants(crop, tone):
    from PIL import Image
    yield "lower",crop,False
    if tone:
        for mode in ("sqrt","shadow"):
            yield mode,crop.point(tone_table(mode)),False
    else:
        yield "reflected",crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT),True


def run(db,records, *, tone=False):
    from detection import Detector, MEGADETECTOR
    from profile_trial import available
    from snapshot_review import SnapshotGuard
    from raw_proposals import verify
    from fit_guard import healthy,public_stats
    guard = SnapshotGuard()

    def check():
        available()
        guard()
        available()
        if not healthy(public_stats(ROOT/"local/obs-counters.json")):
            raise RuntimeError("OBS health unavailable or degraded")

    if (not 1<=len(records)<=(4 if tone else 3) or len({s["source"] for s in records})!=len(records)
            or any(s.get("scope")!="foreground only" for s in records)):
        raise ValueError("Expected distinct foreground samples within the trial limit")
    detector = None
    results = []
    for record in records:
        image,saved = verify(db,record)
        targets = record["targets"]
        groups,final = verified_views(saved,image.size)
        if detector is None:
            detector = Detector(ROOT/"local/models/mdv6.onnx",snapshot_guard=check)
            if detector.checksum!=MEGADETECTOR:
                raise ValueError("Unexpected detector")
        item = dict(source=record["source"],targets=len(targets))
        for key,boxes in (("full",suppress(groups[0])),("tiled",final)):
            item[key] = dict(strong=sorted(match(targets,[dict(box=p.box) for p in boxes])))
        crop = image.crop(REGION)
        for name,pixels,flip in variants(crop,tone):
            boxes = detector.detect(pixels,threshold=.2)
            candidates = [dict(box=source(p.box,flip),score=p.score) for p in boxes]
            item[name] = dict(**assignments(targets,candidates),proposals=candidates,
                              forward_ms=detector.forward_ms)
        results.append(item)
    return dict(timestamp=datetime.now(UTC).isoformat(),annotation=digest(records),
                detector=detector.checksum,region=REGION,trace=detector.trace,frames=results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations",type=Path)
    parser.add_argument("--tone",action="store_true")
    args = parser.parse_args()
    path=ROOT/json.loads((ROOT/"config.json").read_text())["database"]
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        print(json.dumps(run(db,json.loads(args.annotations.read_text()),tone=args.tone)))
