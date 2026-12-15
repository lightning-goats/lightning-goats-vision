"""Measure saved detections on complete training scenes. No image or inference access."""

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from detector_audit import match
from recognition import digest

ROOT = Path(__file__).resolve().parent


def scores(targets, detections):
    matched = match(targets, detections)
    # A crowded prediction covering most of two animals warrants visual inspection.
    def covered(box, target):
        a,b,c,d = box
        x,y,r,s = target
        overlap = max(0, min(c,r)-max(a,x)) * max(0, min(d,s)-max(b,y))
        return overlap >= .60 * (r-x) * (s-y)
    return {"frames": 1, "empty": int(not targets), "targets": len(targets),
            "hits": len(matched), "misses": len(targets)-len(matched),
            "unmatched": len(detections)-len(matched),
            "empty_detections": len(detections) if not targets else 0,
            "possible_merges": sum(sum(covered(p["box"], t) for t in targets) >= 2 for p in detections)}


def audit(db, provisional=None):
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    result = {"scope": "operator" if provisional is None else "provisional", "split": "train",
              "iou": .50, "scored": 0, "assisted": 0, "runs": []}
    if not {"dataset_roles", "snapshot_runs"} <= tables:
        return result
    if provisional is None:
        if "scene_reviews" not in tables:
            return result
        rows = db.execute("""SELECT r.record FROM scene_reviews r
            JOIN (SELECT session, MAX(revision) AS revision FROM scene_reviews GROUP BY session) latest
            USING (session, revision)
            JOIN dataset_roles d ON d.kind='session' AND d.identifier=r.session AND d.split='train'
            ORDER BY r.session""")
        records = (json.loads(row[0]) for row in rows)
    else:
        records = sorted(provisional, key=lambda x: x["source"])
    seen = set()
    groups = defaultdict(list)
    zone = ZoneInfo("America/Denver")
    for record in records:
        session = record["source"]
        if session in seen:
            raise ValueError("Duplicate scene")
        seen.add(session)
        if record["state"] == "unreviewed":
            continue
        targets = record["targets"]
        if (record["state"] != ("complete" if targets else "empty") or len(targets) > 8 or
                any(len(t) != 4 or any(type(n) is not int for n in t)
                    or not 0 <= t[0] < t[2] or not 0 <= t[1] < t[3] for t in targets)):
            raise ValueError("Invalid scene")
        row = db.execute("""SELECT report FROM snapshot_runs JOIN dataset_roles d
            ON d.kind='session' AND d.identifier=checksum AND d.split='train' WHERE checksum=?""",
                         (session,)).fetchone()
        if not row:
            continue
        report = json.loads(row[0])
        if "detections" not in report or ("received" in record and report["received"] != record["received"]):
            continue
        day = datetime.fromisoformat(report["received"]).astimezone(zone).date().isoformat()
        if not db.execute("SELECT 1 FROM dataset_roles WHERE kind='day' AND identifier=? AND split='train'",
                          (day,)).fetchone():
            continue
        base = report["detections"]
        if report["proposals"] != len(base):
            continue
        result["scored"] += 1
        result["assisted"] += int(record.get("assisted", False))
        key = report["detector"], report["backend"], report["channel"], report["threshold"]
        version = digest(record)
        baseline = scores(targets, base)
        groups[key + (None,)].append((version, baseline, baseline))
        extra = report.get("comparison")
        if extra and not extra["truncated"]:
            groups[key + (extra["threshold"],)].append((version, scores(targets, base+extra["extra"]), baseline))
    for (model, backend, channel, threshold, lower), frames in groups.items():
        totals = {k: sum(row[k] for _,row,_ in frames) for k in frames[0][1]}
        if lower is not None:
            totals["paired_baseline"] = {"threshold": threshold, **{
                k: sum(row[k] for _,_,row in frames) for k in frames[0][1]}}
        result["runs"].append({"detector": model, "backend": backend, "channel": channel,
                               "threshold": threshold if lower is None else lower,
                               "scenes": digest(sorted(v for v,_,_ in frames)), **totals})
    return result


def summary(store):
    try:
        with store.connect() as db:
            db.execute("BEGIN")
            return audit(db)
    except (sqlite3.Error, ValueError, KeyError, TypeError):
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--provisional", type=Path, help="Separate provisional scene list for exploration")
    args = parser.parse_args()
    path = ROOT / json.loads(args.config.read_text())["database"]
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        print(json.dumps(audit(db, json.loads(args.provisional.read_text()) if args.provisional else None), indent=2))
