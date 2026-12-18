"""Read-only training audit of simultaneous views as a veto on composite detections."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import median
from math import isfinite

from crop_queue import review_groups
from recognition import digest, NAMES
from regions import suppress
from tracking import covers, overlapping, spans_pair, MAX_ANIMALS
from view_evidence import Candidate, training_reports, verified_views


def reviews(db, key, received):
    rows = db.execute("""SELECT id,provenance,label,revision FROM crops
        WHERE json_extract(provenance,'$.source')='approved-recording'
        AND json_extract(provenance,'$.session')=? ORDER BY id""", (key,))
    items = [dict(id=i,provenance=json.loads(raw),label=name,revision=rev)
             for i,raw,name,rev in rows]
    conflicts, duplicates = review_groups(items,NAMES,db)
    excluded = set(duplicates) | {i for group in conflicts for i in group["ids"]}
    result = []
    for item in items:
        meta = item["provenance"]
        if (item["id"] in excluded or item["label"] not in NAMES or
                meta.get("origin") not in ("instar-snapshot","instar-manual") or
                meta.get("frame_size") != [1280,720] or meta.get("channel") != 13 or
                meta.get("captured_utc") != received or meta.get("timestamp_basis") != "received"
                or not meta.get("box")):
            continue
        result.append((item["label"],meta["box"],item["id"],item["revision"]))
    return result


def evidence(primary, groups, refs):
    counts = Counter()
    blocked = overlapping([p.box for p in primary])
    for i,p in enumerate(primary):
        paired = len({name for name,box,*_ in refs if covers(p.box,box)}) >= 2
        held = i in blocked or len(primary)>MAX_ANIMALS
        counts.update(boxes=1, paired=int(paired), held=int(held), paired_clear=int(paired and not held))
        for threshold,views in groups.items():
            warned = any(j != p.origin and spans_pair(p.box,[q.box for q in view])
                         for j,view in enumerate(views))
            if warned:
                counts[threshold+"_warnings"] += 1
                counts[threshold+"_paired"] += int(paired)
                counts[threshold+"_additional"] += int(not held)
                counts[threshold+"_additional_paired"] += int(paired and not held)
    return counts


def single_tile(primary, groups, report, refs):
    """Replay each fixed tile as an independent alternative to running all four."""
    blocked = overlapping([p.box for p in primary])
    for index,region in enumerate(report["views"][1:],1):
        # Only spend a second pass for a clear full-frame proposal mostly in this tile.
        if len(primary)>MAX_ANIMALS or not any(i not in blocked and covers(region["region"],p.box)
                                                for i,p in enumerate(primary)):
            continue
        other = [[],groups["strong"][index]]
        stats = evidence(primary,{"tile":other},refs)
        times = report.get("forward_ms")
        cost = times[index] if isinstance(times,list) and len(times)==5 else None
        yield index, stats["tile_additional"], stats["tile_additional_paired"], cost


def audit(db):
    sources = []
    totals = {"full":Counter(), "pooled":Counter()}
    tiles = [Counter(frames=0,added=0,paired=0) for _ in range(4)]
    timings = [[] for _ in tiles]
    rejected = weak = 0
    for key,report in training_reports(db):
        result = verified_views(report,(1280,720))
        if result is None or report.get("proposals") != len(result[1]):
            rejected += 1
            continue
        by_view,final = result
        groups = {"strong":[suppress(group) for group in by_view]}
        groups["weak"] = [suppress([Candidate(tuple(p["box"]),p["score"],j)
                                    for p in v["predictions"]])
                          for j,v in enumerate(report["views"])]
        weak += sum(p["score"]<.40 for v in report["views"] for p in v["predictions"])
        refs = reviews(db,key,report["received"])
        sources.append(digest([key,report,refs]))
        for index,added,paired,ms in single_tile(groups["strong"][0],groups,report,refs):
            tiles[index-1].update(frames=1,added=added,paired=paired)
            if type(ms) in (int,float) and isfinite(ms) and ms>0:
                timings[index-1].append(ms)
        for name,items in (("full",groups["strong"][0]),("pooled",final)):
            totals[name].update(evidence(items,groups,refs))
    return dict(version=digest(sources),frames=len(sources),rejected=rejected,
                weak_candidates=weak,totals=totals,tiles=[
                    dict(count,timed=len(times),median_ms=median(times) if times else None)
                    for count,times in zip(tiles,timings,strict=True)])


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    path = root/json.loads((root/"config.json").read_text())["database"]
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        print(json.dumps(audit(db),indent=2))
