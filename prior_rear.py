"""Chronological rear proposal replay on separately marked training receipts."""
import argparse
from collections import Counter
from datetime import UTC,datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

from dashboard import ROOT,Store
from detector_audit import match
from detector_dataset import labels
from fit_guard import diagnostic
from rear_change import ROI,candidates,local,plane,select
from rear_filter import filter_rows
from recognition import digest
from reviewed_dataset import save
from snapshot_archive import cutoff,describe,MAX_JPEG


def inside(box):
    x,y,r,b=box
    a,c,d,e=ROI
    return 2*a<=x+r<2*d and 2*c<=y+b<2*e


def interior(box):
    left,top,right,bottom=ROI
    x,y,r,b=box
    return left<x<r<right and top<y<b<bottom


def choose(pool,day,minute):
    return select({k:v for k,v in pool.items() if v[0]<day},day,minute)


def score(targets,base,new,clear):
    labels(targets,[1280,720])
    if any(not inside(b) for b in targets):
        raise ValueError("Mark rear centers only")
    def upper(box):
        return box[1]+box[3]<2*256
    if clear and any(upper(b) for b in targets):
        raise ValueError("Conflicting clear sector")
    # Preserve all baseline boxes for suppression, even those centered outside the ROI.
    extras=filter_rows(targets,base,new)["disjoint"]["extra"]
    hits=match(targets,base)
    remaining=[b for i,b in enumerate(targets) if i not in hits]
    found=match(remaining,extras)
    # Filter after suppression. A rejected border fragment cannot revive an earlier loser.
    safe=[p for p in extras if interior(p["box"])]
    retained=match(remaining,safe)
    return dict(interior_added=len(retained),interior_unmatched=len(safe)-len(retained),
                interior_upper_extras=sum(upper(p["box"]) for p in safe) if clear else 0,
                targets=len(targets),hits=len(hits),added=len(found),unmatched=len(extras)-len(found),
                clear=int(clear),upper_extras=sum(upper(p["box"]) for p in extras) if clear else 0)


def pool_for(store,day):
    root=store.path.parent
    days=json.loads((root/"recording-days.json").read_text())
    if days.get(day)!="train":
        raise ValueError("Training date required")
    oldest=cutoff(root)
    with store.connect() as db:
        roles={(k,v) for k,v in db.execute("SELECT kind,identifier FROM dataset_roles WHERE split='train'")}
    pool={}
    for path in sorted((root/"recordings/instar").glob("instar-*.jpg")):
        info=describe(path,oldest)
        if not info or info["channel"]!=13:
            continue
        date,minute=local(info["received"])
        key=info["session"]
        if date<=day and days.get(date)=="train" and ("day",date) in roles and ("session",key) in roles:
            pool[key]=date,minute,path
    return pool


def run(store,notes,check):
    started=time.monotonic()
    day=notes["day"]
    pool=pool_for(store,day)
    cache={}
    def read(key):
        if key not in cache:
            check()
            path=pool[key][2]
            if not describe(path,cutoff(store.path.parent)):
                raise ValueError("Receipt expired")
            with path.open("rb") as f:
                raw=f.read(MAX_JPEG+1)
            if len(raw)>MAX_JPEG or sha256(raw).hexdigest()!=key:
                raise ValueError("Receipt changed")
            cache[key]=plane(raw)
        return cache[key]
    totals=Counter()
    rows={}
    if not 1<=len(notes["targets"])<=12 or not set(notes["clear_upper"])<=notes["targets"].keys():
        raise ValueError("Invalid trial size or controls")
    for k,boxes in notes["targets"].items():
        check()
        if k not in pool or pool[k][0]!=day:
            raise ValueError("Invalid query date")
        refs=choose(pool,day,pool[k][1])
        with store.connect() as db:
            row=db.execute("SELECT report FROM snapshot_runs WHERE checksum=?",(k,)).fetchone()
        report=json.loads(row[0]) if row else {}
        if (report.get("channel")!=13 or report.get("threshold")!=.4
                or report.get("received")!=describe(pool[k][2],cutoff(store.path.parent))["received"]
                or not isinstance(report.get("detections"),list) or report["proposals"]!=len(report["detections"])):
            raise ValueError("Missing baseline")
        new=candidates(read(k),[read(ref) for ref in refs])
        counts=score(boxes,report["detections"],new,k in notes["clear_upper"])
        rows[k]=dict(references=refs,proposed=new,baseline=digest(report),counts=counts)
        totals.update(counts)
    check()
    current=pool_for(store,day)
    if any(current.get(key)!=pool[key] for key in cache):
        raise ValueError("Changed roles or retention")
    return dict(notes=digest(notes),scope="assistant training",day=day,rows=rows,counts=totals,
                references=len(cache)-len(rows),elapsed_s=time.monotonic()-started,
                timestamp=datetime.now(UTC).isoformat(),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notes",type=Path)
    parser.add_argument("checksum")
    args=parser.parse_args()
    notes=json.loads(args.notes.read_text())
    if digest(notes)!=args.checksum:
        raise ValueError("Changed notes")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    with diagnostic(True) as check:
        result=run(store,notes,check)
        save(store.path.parent/("prior-rear-"+digest(result)[:16]+".json"),result)
        print(result["counts"],result["references"],result["elapsed_s"])
