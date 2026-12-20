"""Score extra confirmation following a contested anonymous assignment at 5 Hz."""
from collections import Counter
import json

from arrival_replay import simulate
from identity_replay import STEP_MS


def timing(rows):
    """Delay from arrival to first correct label and longest wrong run per animal."""
    start = 5 * STEP_MS
    delays = {}
    wrong = {}
    longest = 0
    for ms,_,truth,label in rows:
        if ms < start:
            continue
        if label == truth:
            delays.setdefault(truth,ms-start)
        if label and label != truth:
            last, prior, length = wrong.get(truth,(None,None,0))
            length = length+STEP_MS if last==ms-STEP_MS and prior==label else STEP_MS
            wrong[truth] = ms,label,length
            longest = max(longest,length)
    return dict(first_correct_ms={name:delays.get(name) for name in ("Nova","Cosmo")},
                longest_wrong_ms=longest)


def compare(title, needed, **options):
    reports = []
    for limit in (3,needed):
        counts, rows = simulate(margin=1.,arrival_needed=limit,ticks=24,**options)
        reports.append((counts | timing(rows),rows))
    (before,a),(after,b) = reports
    if any(x[:3]!=y[:3] for x,y in zip(a,b,strict=True)):
        raise ValueError("Inconsistent tracking inputs")
    return dict(title=title,before=before,after=after,rows=[x+[y[3]] for x,y in zip(a,b,strict=True)])


def audit(needed):
    cases = [compare("Correct on arrival",needed,burst=0),
             compare("Five wrong updates",needed,burst=5),
             compare("Both names reversed",needed,burst=5,reciprocal=True),
             compare("One missed frame after arrival",needed,burst=6,missing=True),
             compare("Ten wrong updates",needed,burst=10),
             compare("Wrong until the end",needed,burst=19)]
    trials = []
    for reciprocal in (False,True):
        for burst in (0,1,3,5,6,7,10,19):
            totals = Counter()
            longest = 0
            delays = []
            for reverse in (False,True):
                for offset in (-15,-4,0,4,15):
                    counts, rows = simulate(margin=1.,burst=burst,reverse=reverse,offset=offset,
                                            arrival_needed=needed,ticks=24,reciprocal=reciprocal)
                    totals.update(counts)
                    times = timing(rows)
                    longest = max(longest,times["longest_wrong_ms"])
                    delays.extend(times["first_correct_ms"].values())
            trials.append(dict(needed=needed,reciprocal=reciprocal,burst=burst,**totals,
                               longest_wrong_ms=longest,unrecovered=delays.count(None),
                               latest_correct_ms=max((t for t in delays if t is not None),default=None)))
    return dict(identity_cases=cases,trials=trials)


if __name__ == "__main__":
    print(json.dumps({str(n):audit(n) for n in (3,4,6)},allow_nan=False))
