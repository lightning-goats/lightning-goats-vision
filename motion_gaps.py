"""Summarize simulated tag paints separately from recognition metrics."""
import math

COUNTS=("visible","drawn","wrong","absent","outside","unsupported","duplicate","expired")


def summarize(rows,limit):
    def quantiles(key):
        values=sorted(v for r in rows.values() for v in r[key])
        if not values:
            raise ValueError("No observations")
        return [round(values[math.ceil(p*len(values))-1],2) for p in (.5,.95)]
    totals={k:sum(r[k] for r in rows.values()) for k in COUNTS}
    for r in rows.values():
        if (r["duplicate"] or r["expired"] or len(r["ages"])!=r["drawn"]
                or len(r["distances"])+r["absent"]!=r["drawn"]
                or not all(0<=v<limit for v in r["ages"])):
            raise ValueError("Inconsistent or unsafe draw")
    return dict(**totals,age=quantiles("ages"),distance=quantiles("distances"),
                cases={k:{n:r[n] for n in COUNTS} for k,r in rows.items()})


def measure(clips,trial):
    for width,height in ((512,288),(1920,1080)):
        for delay,drops in ((0,0),(0,3),(80,0),(80,3)):
            for limit in (650,250,200):
                rows=trial([clips,width,height,delay,drops,limit])
                if set(rows)!={c["encounter"] for c in clips}:
                    raise ValueError("Incomplete cases")
                yield dict(width=width,delay=delay,drops=drops,limit=limit,**summarize(rows,limit))
