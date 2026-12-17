"""Compare cheaper detector layouts on the same saved training inputs without inference."""

import argparse
from collections import Counter,defaultdict
from contextlib import closing
from itertools import combinations
import json
from math import ceil,isfinite
from pathlib import Path
import sqlite3
from statistics import median

from detector_audit import match
from recognition import digest
from regions import PEN,WIDE_PEN,suppress,views
from scene_audit import scores
from snapshot_archive import training_scene
from view_evidence import export,training_reports,verified_views

LABELS = ("full","upper left","lower left","upper right","lower right")
ALL = tuple(range(5))
LAYOUTS = [ALL,*combinations(ALL,1),*combinations(ALL,2)]
REGIONS = views(1280,720,tiled=True)


def best_fraction(box,layout,regions=REGIONS):
    """Maximum possible IoU with any prediction confined to one selected view."""
    x,y,r,b = box
    if not 0<=x<r<=1280 or not 0<=y<b<=720:
        raise ValueError("Out-of-frame annotation")
    area = (r-x)*(b-y)
    return max(max(0,min(r,c)-max(x,a))*max(0,min(b,d)-max(y,t))/area
               for a,t,c,d in (regions[i] for i in layout))


def geometry(db):
    """Use all complete training reviews, even those predating per-view logs."""
    selected = []
    for key, in db.execute("SELECT identifier FROM dataset_roles WHERE kind='session' AND split='train' ORDER BY identifier"):
        record = review(db,key)
        if (record and record["frame_size"]==[1280,720] and
                training_scene(db,dict(session=key,received=record["received"]),record)):
            selected.append(record)
    targets = [t for r in selected for t in r["targets"]]
    regions = REGIONS + [PEN,WIDE_PEN]
    rows = []
    for name,layout in [(LABELS[i],(i,)) for i in ALL]+[
            ("pen",(5,)),("wide pen",(6,)),("upper left + lower right",(1,4)),("lower left + upper right",(2,3))]:
        fractions = [best_fraction(t,layout,regions) for t in targets]
        rows.append(dict(layout=name,fully_inside=fractions.count(1),outside=fractions.count(0),
                         impossible=sum(f<.5 for f in fractions)))
    return dict(version=digest(selected),frames=len(selected),targets=len(targets),layouts=rows)


def review(db,key):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='scene_reviews'").fetchone():
        return None
    row = db.execute("SELECT record FROM scene_reviews WHERE session=? ORDER BY revision DESC LIMIT 1",
                     (key,)).fetchone()
    if row:
        record = json.loads(row[0])
        if record.get("kind")=="operator scene review" and record.get("state")!="unreviewed":
            return record


def audit(db,drafts=None):
    """Compare proposal agreement for all logs. Score annotations only in the requested scope."""
    supplied = {}
    for record in drafts or []:
        if record["source"] in supplied:
            raise ValueError("Duplicate draft")
        supplied[record["source"]] = record
    groups = {}
    for key,report in training_reports(db):
        record = review(db,key) if drafts is None else supplied.get(key)
        if drafts is not None and not record:
            continue
        if record and (record["received"]!=report["received"] or record["source"]!=key or
                       record["frame_size"]!=[1280,720] or
                       record["state"]!=("complete" if record["targets"] else "empty")):
            raise ValueError("Mismatched annotation")
        result = verified_views(report,(1280,720))
        if result is None or report.get("proposals")!=len(report["detections"]):
            continue
        raw,final = result
        versions,stats,times = groups.setdefault(report["detector"],([],defaultdict(Counter),defaultdict(list)))
        versions.append(digest([key,report,record]))
        reference = [p.box for p in final]
        ms = report.get("forward_ms")
        timed = isinstance(ms,list) and len(ms)==5 and all(
            type(v) in (int,float) and isfinite(v) and v>0 for v in ms)
        if record:
            targets = record["targets"]
            original = set(match(targets,report["detections"]))
        for layout in LAYOUTS:
            # A discarded proposal can reappear when its suppressor is omitted.
            boxes = export(suppress([p for i in layout for p in raw[i]]))
            totals = stats[layout]
            totals.update(frames=1,boxes=len(boxes),blank=int(not boxes),
                          reference=len(reference),agreement=len(match(reference,boxes)))
            if timed:
                times[layout].append(sum(ms[i] for i in layout))
            if record:
                hits = set(match(targets,boxes))
                row = scores(targets,boxes)
                fractions = [best_fraction(t,layout) for t in targets]
                totals.update(annotated=1,gained=len(hits-original),lost=len(original-hits),
                              outside=fractions.count(0),impossible=sum(f<.5 for f in fractions),
                              fully_inside=fractions.count(1),
                              **{k:row[k] for k in ("targets","hits","clear_hits","unmatched","possible_merges")})
    runs = []
    for model,(versions,stats,times) in groups.items():
        rows = []
        for layout in LAYOUTS:
            values = sorted(times[layout])
            row = dict(layout=" + ".join(LABELS[i] for i in layout),calls=len(layout),
                       includes_first=0 in layout,timed=len(values),**stats[layout])
            if values:
                row.update(median_ms=round(median(values),2),p95_ms=round(values[ceil(.95*len(values))-1],2))
            rows.append(row)
        runs.append(dict(model=model,version=digest(versions),layouts=rows))
    return dict(scope="operator" if drafts is None else "provisional",runs=runs)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--provisional",type=Path)
    mode.add_argument("--geometry",action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    path = root/json.loads((root/"config.json").read_text())["database"]
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        data = json.loads(args.provisional.read_text()) if args.provisional else None
        print(json.dumps(geometry(db) if args.geometry else audit(db,data),indent=2))
