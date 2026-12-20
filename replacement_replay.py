"""Paired synthetic replays of identity confirmation after one missing update."""
from collections import Counter
import json

from arrival_confirmation import timing
from arrival_replay import simulate


def compare(title, **options):
    results = []
    for limit in (None,.5):
        counts, rows = simulate(margin=1.,arrival_needed=6,missing=True,
                                ticks=24,replacement_iou=limit,**options)
        results.append((counts | timing(rows),rows))
    (before,a),(after,b) = results
    if any(x[:3]!=y[:3] for x,y in zip(a,b,strict=True)):
        raise ValueError("Anonymous assignments changed")
    return dict(title=title,before=before,after=after,
                rows=[x+[y[3]] for x,y in zip(a,b,strict=True)])


def audit():
    cases = [compare("Clean return",burst=0),
             compare("Six bad updates",burst=6,reciprocal=True),
             compare("Six bad updates, reversed order",burst=6,reciprocal=True,reverse=True),
             compare("Shift by 35 pixels",burst=6,shift=35,reciprocal=True),
             compare("Persistent error",burst=19,reciprocal=True)]
    trials = []
    for burst in (0,6,10,19):
        for shift in (-50,-35,-15,0,15,35,50):
            totals = {side:Counter() for side in ("before","after")}
            for reverse in (False,True):
                for offset in (-15,-4,0,4,15):
                    case = compare("",burst=burst,shift=shift,reciprocal=True,
                                   reverse=reverse,offset=offset)
                    for side,c in totals.items():
                        r = case[side]
                        c.update({k:v for k,v in r.items() if type(v) is int and k!="longest_wrong_ms"})
                        c["longest_wrong_ms"] = max(c["longest_wrong_ms"],r["longest_wrong_ms"])
                        delays = list(r["first_correct_ms"].values())
                        c["unrecovered"] += delays.count(None)
                        c["latest_ms"] = max([c["latest_ms"]]+[v for v in delays if v is not None])
            trials.append(dict(burst=burst,shift=shift,**totals))
    return dict(identity_cases=cases,trials=trials)


if __name__ == "__main__":
    print(json.dumps(audit(),allow_nan=False))
