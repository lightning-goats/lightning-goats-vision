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
