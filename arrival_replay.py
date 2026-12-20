"""Rehearse competing arrivals with anonymous tracking and independent identity scores."""
from collections import Counter
import json

from identity import IdentityGate, Observation
from identity_replay import NAMES, STEP_MS
from tracking import Detection, Tracker


def simulate(*, margin, reverse=False, offset=0, burst=1, method="motion", gap=False,
             arrival_needed=None, reciprocal=False, missing=False, ticks=16,
             replacement_iou=None, shift=0, reset_velocity=False, stride=0):
    tracker = Tracker(method, arrival_margin=margin, reset_arrival_velocity=reset_velocity)
    gate = IdentityGate(NAMES,arrival_needed=arrival_needed,
                        replacement_iou=replacement_iou)
    rows, counts = [], Counter()
    last = {}
    occupied = {}
    for tick in range(ticks):
        frame = [("Nova",100, "Nova")]
        if gap and tick==4:
            frame = []
        if tick>=5:
            wrong = tick < 5+burst
            incumbent = ("Cosmo" if reciprocal else None) if wrong else "Nova"
            frame = [("Nova",50+offset,incumbent),
                     ("Cosmo",150+offset,"Nova" if wrong else "Cosmo")]
            if stride:
                # Continue the original motion, then stop after two updates.
                steps = min(tick-5,2)
                frame[0] = ("Nova",50+offset-steps*stride,incumbent)
            if tick >= 7:
                frame = [(truth,x+shift,name) for truth,x,name in frame]
            if missing and tick == 6:
                frame = []
            if reverse:
                frame.reverse()
        boxes = [Detection((x-50,0,x+50,100)) for _,x,_ in frame]
        matches = tracker.step(0,tick,boxes)
        observations = [Observation.from_match(m,{name:.96} if name else {},box.box)
                        for m,(_,_,name),box in zip(matches,frame,boxes,strict=True)]
        shown = gate.update(0,tick,observations)
        counts["duplicates"] += int(len(shown)!=len(set(shown.values())))
        for m,(truth,_,_) in zip(matches,frame,strict=True):
            label = shown.get(m.track)
            rows.append([tick*STEP_MS,m.track,truth,label])
            counts["correct"] += int(label==truth)
            counts["wrong_ms"] += STEP_MS*int(bool(label and label!=truth))
            counts["withheld_ms"] += STEP_MS*int(not label)
            counts["switches"] += int(label is not None and last.get(m.track,label)!=label)
            counts["handoffs"] += int(occupied.get(m.track,truth)!=truth)
            occupied[m.track] = truth
            if label:
                last[m.track] = label
    return dict(counts),rows


def pair(title, *, margin=.10, **options):
    before, a = simulate(margin=0.,**options)
    after, b = simulate(margin=margin,**options)
    rows = []
    for old,new in zip(a,b,strict=True):
        if old[:3]!=new[:3]:
            raise ValueError("Changed association")
        rows.append(old+[new[3]])
    return dict(title=title,before=before,after=after,rows=rows)


def report(margin=.10):
    from functools import partial
    compare = partial(pair,margin=margin)
    cases = [compare("Equal distance, one wrong update"),
             compare("Same arrival in reverse order",reverse=True),
             compare("Equal distance, correct predictions",burst=0,reverse=True),
             compare("Near tie, two wrong updates",offset=-4,burst=2),
             compare("Unequal distance, closer newcomer",offset=-15),
             compare("One empty update before arrival",gap=True),
             compare("Five wrong updates",burst=5)]
    trials = []
    for method in ("motion","overlap","appearance"):
        for burst in (0,1,2,3,5):
            totals = {k:Counter() for k in ("before","after")}
            for reverse in (False,True):
                for offset in (-15,-4,0,4,15):
                    r = compare("",method=method,reverse=reverse,offset=offset,burst=burst)
                    for key in totals:
                        totals[key].update(r[key])
            trials.append(dict(method=method,burst=burst,**totals))
    return dict(identity_cases=cases,trials=trials)


if __name__ == "__main__":
    print(json.dumps({str(m):report(m) for m in (.10,1.)}))
