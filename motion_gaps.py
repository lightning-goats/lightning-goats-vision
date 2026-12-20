"""Summarize simulated tag paints separately from recognition metrics."""
import math

COUNTS=("visible","drawn","wrong","absent","outside","unsupported","duplicate","expired")


def summarize(rows,limit):
    if limit=="strict":
        limit=200
    if limit in ("guard","motion","track"):
        limit=300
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


def measure(clips,trial,*,fast=False,compare=False):
    for width,height in ((512,288),(1920,1080)):
        cases=((0,0,0),(80,0,0),(80,3,-1),(80,3,0),(80,3,1)) if fast else (
            (0,0,0),(0,3,0),(80,0,0),(80,3,0))
        for delay,drops,shift in cases:
            for limit in (("motion","track","strict") if compare else (650,250,200,"guard","motion")):
                rows=trial([clips,width,height,delay,drops,limit,fast,shift])
                if set(rows)!={c["encounter"] for c in clips}:
                    raise ValueError("Incomplete cases")
                totals=summarize(rows,limit)
                if (limit=="strict" or (limit=="motion" and not compare)) and (totals["wrong"] or totals["absent"] or totals["unsupported"]):
                    raise ValueError("Motion guard displayed an unsupported or misplaced tag")
                yield dict(width=width,fast=fast,shift=shift,delay=delay,drops=drops,limit=limit,**totals)
