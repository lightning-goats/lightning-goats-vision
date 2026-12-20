"""Average the nearest score over equally sized subsets of each animal's references."""
from math import comb, fsum, isfinite

from recognition import NAMES


def expected_max(values,k):
    n = len(values)
    if not 1<=k<=n or not all(isfinite(x) for x in values):
        raise ValueError("Invalid sample")
    # With distinct ranks, rank i wins iff the other k-1 ranks are below i.
    return fsum(v*(comb(i,k-1)/comb(n,k)) for i,v in enumerate(sorted(values)) if i>=k-1)


def balance(ranked):
    groups = {name:[] for name in NAMES}
    for score,r in ranked:
        if r["split"]!="train" or r["label"] not in groups:
            raise ValueError("Expected training references")
        groups[r["label"]].append(score)
    k = min(map(len,groups.values()))
    scores = {name:expected_max(values,k) for name,values in groups.items()}
    first,second = sorted(scores,key=scores.get,reverse=True)[:2]
    return dict(k=k,scores=scores,name=first,margin=scores[first]-scores[second],
                counts={name:len(values) for name,values in groups.items()})


def paired(batches):
    from collections import Counter
    from recognition import digest
    if len(batches)!=2:
        raise ValueError("Expected both batches")
    a,b = batches
    for i,d in enumerate(batches):
        if d["batch"]!=i or d["checksum"]!=digest({k:v for k,v in d.items() if k!="checksum"}):
            raise ValueError("Invalid batch")
    if any(a[k]!=b[k] for k in ("revision","selection","margin","source","positions","support")):
        raise ValueError("Unpaired reports")
    rows = sorted(a["results"]+b["results"],key=lambda r:r["id"])
    ids = {r["id"] for r in rows}
    if (len(ids)!=len(rows) or Counter(r["actual"] for r in rows)!=a["support"]
            or len(a["results"])!=(len(rows)+1)//2):
        raise ValueError("Missing or repeated decisions")
    ordered = [r for pair in zip(a["results"],b["results"]) for r in pair]
    if len(rows)%2:
        ordered.append(a["results"][-1])
    if digest([r["id"] for r in ordered])!=a["selection"]:
        raise ValueError("Changed selection")
    stats = {}
    for method in ("original","balanced"):
        confusion = {n:Counter() for n in NAMES}
        for r in rows:
            choice = r[method]
            confusion[r["actual"]][choice["name"] if choice["margin"]>a["margin"] else "unnamed"]+=1
        stats[method] = dict(correct=sum(v[n] for n,v in confusion.items()),
                             wrong=sum(c for n,v in confusion.items() for k,c in v.items()
                                       if k not in (n,"unnamed")),
                             first=sum(r[method]["name"]==r["actual"] for r in rows),
                             confusion=confusion)
    return stats


if __name__=="__main__":
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder = parser.parse_args().folder
    batches = [json.loads((folder/f"ear-balance-{i}.json").read_text()) for i in (0,1)]
    print(json.dumps(paired(batches)))
