"""Replay saved detector views before cross-view suppression. Geometry only."""

from typing import NamedTuple

from regions import suppress, views
from tracking import spans_pair


class Candidate(NamedTuple):
    box: tuple
    score: float
    origin: int


def verified_views(report, size):
    """Recover ordered candidates only when global suppression reproduces the saved result."""
    saved = report.get("views")
    if not isinstance(saved,list) or len(saved)!=5 or report.get("threshold")!=.40:
        return None
    by_view = []
    for index,(view,region) in enumerate(zip(saved,views(*size,tiled=True),strict=True)):
        if (not isinstance(view,dict) or view.get("truncated") is not False
                or view.get("region") != list(region)):
            return None
        predictions = view.get("predictions")
        if not isinstance(predictions,list) or len(predictions)>8:
            return None
        items = []
        for p in predictions:
            if not isinstance(p,dict):
                return None
            box,score = p.get("box"),p.get("score")
            if (not isinstance(box,list) or len(box)!=4 or any(type(n) is not int for n in box)
                    or not region[0]<=box[0]<box[2]<=region[2]
                    or not region[1]<=box[1]<box[3]<=region[3]
                    or type(score) not in (int,float) or not .30<=score<=1):
                return None
            if score>=.40:
                items.append(Candidate(tuple(box),score,index))
        by_view.append(items)
    final = suppress([p for group in by_view for p in group])
    if export(final)!=report.get("detections"):
        return None
    return by_view,final


def export(items):
    return [dict(box=list(p.box),score=round(p.score,5)) for p in items]


def replay(report, size):
    """Return full-view predictions and indices of warned final boxes, or reject incomplete logs."""
    result = verified_views(report,size)
    if result is None:
        return None
    by_view,final = result
    # Suppress within each independent view before looking for distinct animals.
    separate = [suppress(group) for group in by_view]
    warnings = {i for i,p in enumerate(final)
                if any(j!=p.origin and spans_pair(p.box,[q.box for q in group])
                       for j,group in enumerate(separate))}
    return export(separate[0]),warnings


def training_reports(db):
    import json
    from snapshot_archive import training_scene

    for key,raw in db.execute("""SELECT checksum,report FROM snapshot_runs
            JOIN dataset_roles ON kind='session' AND identifier=checksum AND split='train'
            ORDER BY checksum"""):
        report = json.loads(raw)
        if "views" not in report:
            continue
        received = report["received"]
        if not training_scene(db,dict(session=key,received=received),dict(source=key,received=received)):
            continue
        if report.get("channel")!=13 or report.get("backend")!="cuda":
            continue
        yield key,report


def inventory(db):
    """Compare counts and pass timings without reading images or ground truth."""
    from collections import Counter
    from math import ceil, isfinite
    from statistics import median
    from recognition import digest

    groups = {}
    for key,report in training_reports(db):
        stats,versions,times = groups.setdefault(report["detector"],(Counter(),[],[]))
        versions.append(digest([key,report]))
        result = replay(report,(1280,720))
        if result is None or report.get("proposals")!=len(report["detections"]):
            stats["rejected"] += 1
            continue
        full,warnings = result
        n,m = len(full),report["proposals"]
        stats.update(dict(frames=1,full_boxes=n,tiled_boxes=m,warnings=len(warnings),
                          full_blank=int(n==0),tiled_blank=int(m==0),more=int(m>n),fewer=int(m<n)))
        ms = report.get("forward_ms")
        if (isinstance(ms,list) and len(ms)==5 and
                all(type(v) in (int,float) and isfinite(v) and v>0 for v in ms)):
            times.append((ms[0],sum(ms[1:]),sum(ms)))
    runs = []
    for model,(stats,versions,times) in groups.items():
        latency = {}
        for name,values in zip(("first","four_tiles","all"),zip(*times)):
            latency[name] = dict(median=round(median(values),2),
                                 p95=round(sorted(values)[ceil(.95*len(values))-1],2))
        runs.append(dict(model=model,version=digest(versions),timed=len(times),forward_ms=latency,**stats))
    return runs


def suppression_counts(db):
    """Measure opportunities for an entry warning, independently for each saved view."""
    from collections import Counter
    from recognition import digest
    from regions import iou

    totals = {name:Counter() for name in ("full","tiles","pooled")}
    sources = []
    rejected = 0
    for key,report in training_reports(db):
        result = verified_views(report,(1280,720))
        if result is None:
            rejected += 1
            continue
        sources.append(digest([key,report]))
        groups,_ = result
        for i,group in enumerate([*groups,[p for g in groups for p in g]]):
            mode = "full" if i==0 else "pooled" if i==len(groups) else "tiles"
            warnings = set()
            kept = suppress(group,warnings=warnings)
            overlaps = sum(iou(p.box,q.box)>=.10 for j,p in enumerate(kept) for q in kept[:j])
            totals[mode].update(dict(raw=len(group),kept=len(kept),warnings=len(warnings),
                                     close_pairs=overlaps))
    return dict(frames=len(sources),rejected=rejected,version=digest(sources),totals=totals)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suppression",action="store_true")
    args = parser.parse_args()
    from contextlib import closing
    import json
    from pathlib import Path
    import sqlite3
    root = Path(__file__).resolve().parent
    path = root/json.loads((root/"config.json").read_text())["database"]
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        print(json.dumps(suppression_counts(db) if args.suppression else inventory(db),indent=2))
