"""Compare two private MegaDetector reports against the same reviewed targets."""
import argparse
from collections import Counter
import json
from pathlib import Path

from detector_audit import match
from regions import PEN, WIDE_PEN, iou


def assigned(targets, predictions):
    strong = [p for p in predictions if p["score"] >= .40]
    weak = [p for p in predictions if .20 <= p["score"] < .40]
    first = set(match(targets, strong))
    left = [i for i in range(len(targets)) if i not in first]
    extra = match([targets[i] for i in left], weak)
    added = {left[i] for i in extra}
    unused = [p for i,p in enumerate(weak) if i not in extra.values()]
    duplicates = sum(any(iou(p["box"],t) >= .5 for t in targets) for p in unused)
    return first, added, Counter(strong_unmatched=len(strong)-len(first),
                                 weak_duplicates=duplicates, weak_unmatched=len(unused)-duplicates)


def compare(records, full, wide):
    ids = [r["source"] for r in records]
    if not ids or len(set(ids)) != len(ids) or not full["detector"] or full["detector"] != wide["detector"]:
        raise ValueError("Expected unique receipts and the same detector")
    results = {}
    hits = {}
    for name, report, region in (("full",full,(0,0,1280,720)), ("wide",wide,WIDE_PEN)):
        if [f["source"] for f in report["frames"]] != ids:
            raise ValueError("Mismatched receipts or order")
        conv = report["trace"]["convolutions"]
        if set(conv) != {"CUDAExecutionProvider"} or conv["CUDAExecutionProvider"] <= 0:
            raise ValueError("Missing CUDA profile")
        counts = Counter()
        calls = []
        for r,f in zip(records,report["frames"],strict=True):
            if tuple(f["region"]) != region or len(f["forward_ms"]) != 1:
                raise ValueError("Expected one call in the requested region")
            calls.extend(f["forward_ms"])
            a,b,errors = assigned(r["targets"], f["predictions"])
            if (f["strong"]["hits"],f["additional_hits"]) != (len(a),len(b)):
                raise ValueError("Recorded hits changed")
            counts.update(errors)
            for i,(x,y,u,v) in enumerate(r["targets"]):
                group = "edge" if x < PEN[0] or u > PEN[2] else "interior"
                hits.setdefault((r["source"],i,group),{})[name] = 2 if i in a else 1 if i in b else 0
        results[name] = dict(errors=counts, forward_ms=calls)
    for cutoff,level in (("0.40",2),("0.20",1)):
        groups = {k:Counter(both=0,full_only=0,wide_only=0,neither=0) for k in ("edge","interior")}
        for (_,_,group),row in hits.items():
            code = 2*(row["full"]>=level) + (row["wide"]>=level)
            groups[group][("neither","wide_only","full_only","both")[code]] += 1
        results[cutoff] = groups
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("records","full","wide"):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(*(json.loads(p.read_text()) for p in
                               (args.records,args.full,args.wide))),indent=2))
