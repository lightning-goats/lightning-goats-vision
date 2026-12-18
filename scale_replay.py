"""Offline identity veto on abrupt changes in a tracked box's area."""
import argparse
from hashlib import sha256
import json
from math import isfinite, sqrt
from pathlib import Path

from shadow_replay import replay, verify, score
from tracking import area, MAX_ANIMALS


class ScaleVeto:
    """Retain three recent clear boxes. Hold a warning until the original scale returns."""
    def __init__(self, aspect_factor=1.0, *, perspective=False):
        if not isfinite(aspect_factor) or aspect_factor < 1:
            raise ValueError("Expected aspect ratio factor of at least one")
        self.aspect_factor = aspect_factor
        self.perspective = perspective
        self.tick = None
        self.history = {}

    def jump(self, current, previous):
        # A constant pose under uniform magnification keeps its aspect ratio.
        size, aspect = current
        old, ratio = previous
        return (max(size,old) >= 2*min(size,old) and
                max(aspect,ratio) >= self.aspect_factor*min(aspect,ratio))

    @staticmethod
    def smooth_depth(recent, tick, current, ref):
        """Test constant depth velocity under a fixed-pose pinhole projection."""
        if len(recent) < 2 or [t for t,_ in recent[-2:]] != [tick-2, tick-1]:
            return False
        previous, last = (shape for _,shape in recent[-2:])
        ratios = [shape[1] for shape in (ref, previous, last, current)]
        if max(ratios) >= 1.25*min(ratios):
            return False
        a,b,c = (1/sqrt(shape[0]) for shape in (previous, last, current))
        return (b-a)*(c-b) > 0 and abs(2*b-a-c) <= .10*c

    def step(self,tick,tracks):
        if self.tick is None or self.tick+1!=tick:
            self.history.clear()
        self.tick = tick
        self.history = {k:v for k,v in self.history.items() if tick-v[0]<=3}
        denied = set()
        if len(tracks)>MAX_ANIMALS:
            self.history.clear()
            return {t["track"] for t in tracks}
        for t in tracks:
            key = t["track"]
            if t["blocked"]:
                continue
            x,y,r,b = t["box"]
            shape = (area(t["box"]), (r-x)/(b-y))
            _,recent,anchor = self.history.get(key,(tick,[],None))
            recent = [(i,a) for i,a in recent if tick-i<=3]
            ref = anchor or next((a for _,a in recent if self.jump(shape,a)),None)
            if (self.perspective and ref and anchor is None and
                    self.smooth_depth(recent, tick, shape, ref)):
                # Start the next comparison from this supported change.
                # Never lift an existing hold using a motion extrapolation.
                ref, recent = None, recent[-1:]
            if ref and self.jump(shape,ref):
                denied.add(key)
                self.history[key] = (tick,recent,ref)
            else:
                self.history[key] = (tick,(recent+[(tick,shape)])[-3:],None)
        # Track IDs are never recycled. Bound retained history on track churn.
        for key in sorted(self.history,key=lambda k:self.history[k][0])[:-MAX_ANIMALS]:
            del self.history[key]
        return denied


def evaluate(rows,samples,level,aspect_factor=1.0, *, perspective=False):
    events = replay(rows,level)["events"]
    gate = ScaleVeto(aspect_factor, perspective=perspective)
    after,held = [],[]
    for row,event in zip(rows,events,strict=True):
        denied = gate.step(row["geometry"]["tick"],event["tracks"])
        if denied:
            held.append([event["frame"],sorted(denied)])
        after.append(dict(frame=event["frame"],tracks=[
            dict(t,blocked=t["blocked"] or t["track"] in denied) for t in event["tracks"]]))
    return dict(before=score(events,samples)["counts"],after=score(after,samples)["counts"],held=held)


def platform(report,anchors,aspect_factor=1.0, *, perspective=False):
    from motion_audit import compare
    from tracking import Tracker, Detection
    from regions import iou
    compare(report,anchors)
    tracker,gate = Tracker(),ScaleVeto(aspect_factor, perspective=perspective)
    matched = held = extra = 0
    for tick,(frame,box) in enumerate(zip(report["frames"],anchors["boxes"],strict=True)):
        items = [Detection(tuple(p["box"])) for p in frame["items"]]
        tracks = tracker.step("platform",tick,items)
        denied = gate.step(tick,[dict(track=m.track,blocked=m.obstructed,box=p.box)
                                 for p,m in zip(items,tracks,strict=True)])
        overlap,i = max(((iou(box,p.box),i) for i,p in enumerate(items)),default=(0,None))
        if overlap>=.50:
            matched += 1
            held += tracks[i].obstructed
            extra += tracks[i].track in denied
    return dict(matched=matched,blocked=held,additional=extra)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("reference",type=Path)
    parser.add_argument("--platform",action="store_true")
    parser.add_argument("--aspect-factor", type=float, default=1.0)
    parser.add_argument("--perspective", action="store_true")
    args = parser.parse_args()
    raw = args.report.read_bytes()
    ref = json.loads(args.reference.read_text())
    if args.platform:
        print(json.dumps(platform(json.loads(raw),ref,args.aspect_factor,perspective=args.perspective)))
        raise SystemExit
    if ref["source"]!=sha256(raw).hexdigest() or ref["scope"]!="provisional foreground":
        raise ValueError("Expected corresponding foreground boxes")
    days = json.loads((Path(__file__).resolve().parent/"local/recording-days.json").read_text())
    rows = verify(json.loads(raw),days)
    print(json.dumps({level:evaluate(rows,ref["samples"],level,args.aspect_factor,perspective=args.perspective) for level in (.4,.2)}))
