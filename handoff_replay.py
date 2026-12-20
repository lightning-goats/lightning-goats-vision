"""Disentangle changes of animal from changes of displayed name."""
from collections import Counter
import json

from arrival_confirmation import timing
from arrival_replay import simulate
from identity_replay import STEP_MS


def measure(rows):
    owners, tracks, labels = {}, {}, {}
    counts = Counter(dict(arrival=0,later=0,fragments=0,renamed_owner=0,renamed_same=0))
    for ms,track,truth,label in rows:
        if track in owners and owners[track]!=truth:
            counts["arrival" if ms==5*STEP_MS else "later"] += 1
        if truth in tracks and tracks[truth]!=track:
            counts["fragments"] += 1
        if label:
            if track in labels:
                last_truth,last_label = labels[track]
                if last_label!=label:
                    counts["renamed_owner" if last_truth!=truth else "renamed_same"] += 1
            labels[track] = truth,label
        owners[track] = truth
        tracks[truth] = track
    return dict(counts)


def compare(title, **options):
    results = []
    for reset in (False,True):
        counts, rows = simulate(margin=1.,arrival_needed=6,replacement_iou=.5,
                                ticks=24,reset_velocity=reset,**options)
        extra = measure(rows)
        assert extra["arrival"]+extra["later"]==counts["handoffs"]
        assert extra["renamed_owner"]+extra["renamed_same"]==counts["switches"]
        results.append((counts | extra | timing(rows),rows))
    (before,a),(after,b) = results
    combined = []
    for x,y in zip(a,b,strict=True):
        if x[::2]!=y[::2]:
            raise ValueError("Time or animal changed")
        track = x[1] if x[1]==y[1] else f"{x[1]} → {y[1]}"
        combined.append([x[0],track,x[2],x[3],y[3]])
    return dict(title=title,before=before,after=after,rows=combined)


def audit():
    cases = [compare("Stationary return",burst=0,missing=True),
             compare("Motion continues",burst=0,missing=True,stride=50,reverse=True),
             compare("Shift on return",burst=0,missing=True,shift=50),
             compare("Sustained swap",burst=10,missing=True,reciprocal=True)]
    trials = []
    for missing in (False,True):
        for stride in (0,25,50):
            for burst in (0,6,10):
                totals = {side:Counter() for side in ("before","after")}
                for reverse in (False,True):
                    for offset in (-15,-4,0,4,15):
                        for shift in (-50,-35,-15,0,15,35,50):
                            case = compare("",burst=burst,shift=shift,reciprocal=True,
                                           reverse=reverse,offset=offset,stride=stride,missing=missing)
                            for side,c in totals.items():
                                r = case[side]
                                c.update({k:v for k,v in r.items() if type(v) is int and k!="longest_wrong_ms"})
                                c["longest_wrong_ms"] = max(c["longest_wrong_ms"],r["longest_wrong_ms"])
                                delays = list(r["first_correct_ms"].values())
                                c["unrecovered"] += delays.count(None)
                                c["latest_ms"] = max([c["latest_ms"]]+[v for v in delays if v is not None])
                trials.append(dict(missing=missing,stride=stride,burst=burst,**totals))
    return dict(identity_cases=cases,trials=trials)


if __name__ == "__main__":
    print(json.dumps(audit(),allow_nan=False))
