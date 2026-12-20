"""Replay training view logs for detections that reproduce an entire subview."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from recognition import digest
from regions import suppress, views
from view_evidence import training_reports, verified_views


def fills(box,region):
    """Within two source pixels of every boundary, not just a single clipped edge."""
    x,y,u,v = box
    a,b,c,d = region
    return 0<=x-a<=2 and 0<=y-b<=2 and 0<=c-u<=2 and 0<=d-v<=2


def filtered(groups, size=(1280,720)):
    layout = views(*size,tiled=True)
    eligible = [p for i,group in enumerate(groups) for p in group
                if not i or not fills(p.box,layout[i])]
    return suppress(eligible)


def compare(groups, kept, size=(1280,720)):
    after = filtered(groups,size)
    before_boxes = {p.box for p in kept}
    after_boxes = {p.box for p in after}
    return before_boxes-after_boxes,after_boxes-before_boxes


def audit(db):
    counts,labels = Counter(),Counter()
    sources = []
    for key,report in training_reports(db):
        result = verified_views(report,(1280,720))
        if result is None:
            counts["rejected"]+=1
            continue
        groups,kept = result
        removed,added = compare(groups,kept)
        counts.update(frames=1,boxes=len(kept),removed=len(removed),added=len(added))
        notes = []
        for box in sorted(removed):
            hits = [(name,rev) for raw,name,rev in db.execute(
                "SELECT provenance,label,revision FROM crops WHERE json_extract(provenance,'$.session')=?",(key,))
                if tuple(json.loads(raw)["box"])==box]
            labels[hits[0][0] if len(hits)==1 and hits[0][0] else "unresolved"]+=1
            notes.append([box,hits])
        sources.append(digest([key,report,notes]))
    return dict(version=digest(sources),counts=counts,labels=labels)


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    path = root/json.loads((root/"config.json").read_text())["database"]
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        print(json.dumps(audit(db)))
