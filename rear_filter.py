"""Replay spatial exclusions against a frozen training-only brightness comparison."""
import argparse
from collections import Counter
from datetime import UTC,datetime
import json
from pathlib import Path
import subprocess

from dashboard import ROOT,Store
from recognition import digest
from rear_change import local
from rear_probe import compare
from regions import iou
from reviewed_dataset import save
from scene_audit import recover_boxes
from tracking import covers


def filter_rows(targets,base,extra):
    def intersects(p):
        return any(iou(q["box"],p["box"])>0 for q in base)
    def contained(p):
        a=p["box"]
        return any(covers(q["box"],a,.5) or covers(a,q["box"],.5) for q in base)
    variants = dict(original=extra,containment=[p for p in extra if not contained(p)],
                    disjoint=[p for p in extra if not intersects(p)])
    return {name:compare(targets,base,proposals,0) for name,proposals in variants.items()}


def replay(store,report):
    days=json.loads((store.path.parent/"recording-days.json").read_text())
    day=report["day"]
    if days.get(day)!="train" or not 1<=len(report["rows"])<=32:
        raise ValueError("Expected training-only report")
    totals={name:Counter() for name in ("original","containment","disjoint")}
    frames={}
    with store.connect() as db:
        db.execute("BEGIN")
        for row in report["rows"]:
            key=row["session"]
            if key in frames:
                raise ValueError("Repeated session")
            for kind,value in (("day",day),("session",key)):
                if not db.execute("SELECT 1 FROM dataset_roles WHERE kind=? AND identifier=? AND split='train'",
                                  (kind,value)).fetchone():
                    raise ValueError("Training role changed")
            scene=json.loads(db.execute("SELECT record FROM scene_reviews WHERE session=? ORDER BY revision DESC LIMIT 1",
                                        (key,)).fetchone()[0])
            run=json.loads(db.execute("SELECT report FROM snapshot_runs WHERE checksum=?",(key,)).fetchone()[0])
            base=run.get("detections")
            if base is None:
                base=recover_boxes(db,scene,run)
            if (local(scene["received"])[0]!=day or digest(base)!=row["baseline"]
                    or digest(scene)!=row["review"] or run["received"]!=scene["received"]):
                raise ValueError("Changed scene or baseline")
            variants=filter_rows(scene["targets"],base,row["result"]["extra"])
            if variants["original"]!=row["result"]:
                raise ValueError("Unreproducible spatial comparison")
            frames[key]=variants
            for name,r in variants.items():
                totals[name].update(added=len(r["added"]),extra=r["extra_unmatched"],merges=r["possible_merges"],
                                    small=r["small_added"],improved=int(bool(r["added"])),
                                    clean=int(bool(r["added"]) and not r["extra_unmatched"]))
    return dict(source=digest(report),counts=totals,frames=frames)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    data=json.loads(args.report.read_text())
    if args.report.name!="rear-change-"+digest(data)[:16]+".json":
        raise ValueError("Changed report")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    result=replay(store,data)
    result.update(timestamp=datetime.now(UTC).isoformat(),
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    save(store.path.parent/("rear-filter-"+digest(result)[:16]+".json"),result)
    print(result["counts"])
