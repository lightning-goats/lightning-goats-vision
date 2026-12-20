"""Check whether already processed training snapshots can trigger a timely clip."""
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from statistics import median

from recognition import digest
from tracking import overlapping
from view_evidence import training_reports,verified_views
from whole_tile import filtered


def summarize(events):
    buckets={"all":[],"boundary":[],"overlap":[]}
    for received,processed,boxes in events:
        if received.tzinfo is None or processed.tzinfo is None or processed<received:
            raise ValueError("Invalid snapshot times")
        dt=(processed-received).total_seconds()
        buckets["all"].append(dt)
        if any(min(x,y,1280-r,720-b)<=2 for x,y,r,b in boxes):
            buckets["boundary"].append(dt)
        if overlapping(boxes):
            buckets["overlap"].append(dt)
    return {k:dict(count=len(v),median_s=round(median(v),2) if v else None,
                   under_six=sum(s<6 for s in v),under_minute=sum(s<60 for s in v))
            for k,v in buckets.items()}


def audit(db):
    evidence=[]
    items=[]
    for key,r in training_reports(db):
        result=verified_views(r,(1280,720))
        if result is None:
            raise ValueError("Unverified detector report")
        evidence.append(digest([key,r]))
        items.append((datetime.fromisoformat(r["received"]),datetime.fromisoformat(r["processed"]),
                      [p.box for p in filtered(result[0])]))
    return dict(source=digest(evidence),stats=summarize(items))


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    path=root/json.loads((root/"config.json").read_text())["database"]
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        print(audit(db))
