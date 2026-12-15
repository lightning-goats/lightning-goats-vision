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
from recognition import NAMES, digest
from crop_queue import review_groups
from regions import iou
from tracking import MAX_ANIMALS, overlapping
from view_evidence import replay as replay_views

ROOT = Path(__file__).resolve().parent


def discrepancies(targets, detections):
    matched = match(targets, detections)
    # A crowded prediction covering most of two animals warrants visual inspection.
    def covered(box, target):
        a,b,c,d = box
        x,y,r,s = target
        overlap = max(0, min(c,r)-max(a,x)) * max(0, min(d,s)-max(b,y))
        return overlap >= .60 * (r-x) * (s-y)
    used = set(matched.values())
    return {"missed":[i+1 for i in range(len(targets)) if i not in matched],
            "unmatched":[p["box"] for i,p in enumerate(detections) if i not in used],
            "merges":[p["box"] for p in detections if sum(covered(p["box"],t) for t in targets)>=2]}


def clear_predictions(detections):
    """Apply the tracker's first-frame obstruction and capacity checks only."""
    if len(detections)>MAX_ANIMALS:
        return []
    blocked = overlapping([p["box"] for p in detections])
    return [p for i,p in enumerate(detections) if i not in blocked]


def scores(targets, detections):
    errors = discrepancies(targets, detections)
    misses = len(errors["missed"])
    occluded = {i+1 for i in overlapping(targets)}
    clear = clear_predictions(detections)
    return {"frames": 1, "empty": int(not targets), "targets": len(targets),
            "hits": len(targets)-misses, "misses": misses,
            "overlap_targets":len(occluded), "overlap_hits":len(occluded.difference(errors["missed"])),
            "clear_hits":len(match(targets,clear)), "blocked_boxes":len(detections)-len(clear),
            "over_capacity":int(len(detections)>MAX_ANIMALS),
            "disjoint_predictions":sum(all(iou(box,t)==0 for t in targets) for box in errors["unmatched"]),
            "unmatched": len(errors["unmatched"]),
            "empty_detections": len(detections) if not targets else 0,
            "possible_merges": len(errors["merges"])}


def view_comparison(record, report):
    result = replay_views(report,record["frame_size"])
    if result is None:
        return None
    full,warnings = result
    targets,base = record["targets"],report["detections"]
    one,five = set(match(targets,full)),set(match(targets,base))
    clear = clear_predictions(base)
    eligible = [p for i,p in enumerate(base) if i in warnings and p in clear]
    remaining = [p for p in clear if p not in eligible]
    return dict(frames=1,targets=len(targets),full_hits=len(one),tiled_hits=len(five),
                gained=len(five-one),lost=len(one-five),
                full_unmatched=len(full)-len(one),tiled_unmatched=len(base)-len(five),
                clear_hits=len(match(targets,clear)),guarded_hits=len(match(targets,remaining)),
                possible=len(discrepancies(targets,clear)["merges"]),
                warned=len(eligible),warned_possible=len(discrepancies(targets,eligible)["merges"]))


def coverage(record, detections):
    """Group already matched targets by center and size without rematching within a group."""
    size = record.get("frame_size")
    if size is None:
        return {}
    if (not isinstance(size, (list, tuple)) or len(size) != 2 or
            any(type(n) is not int or n <= 0 for n in size)):
        raise ValueError("Invalid scene size")
    width, height = size
    targets = record["targets"]
    matched = match(targets, detections)
    result = {key: {"targets": 0, "hits": 0, "frames": 0}
              for key in ("left", "middle", "right", "upper", "lower", "small", "larger")}
    for key in ("small", "larger"):
        result[key].update(disjoint=0, marginal=0, partial=0, near=0, competing=0)
    for index, (x, y, r, b) in enumerate(targets):
        if r > width or b > height:
            raise ValueError("Target outside scene")
        third = ("left", "middle", "right")[3*(x+r)//(2*width)]
        vertical = "upper" if 3*(y+b) < 2*height else "lower"
        scale = "small" if 100*(r-x)*(b-y) < width*height else "larger"
        if index not in matched:
            overlap = max((iou(targets[index], p["box"]) for p in detections), default=0)
            reason = ("disjoint" if overlap == 0 else "marginal" if overlap < .1 else
                      "partial" if overlap < .3 else "near" if overlap < .5 else "competing")
            result[scale][reason] += 1
        for key in (third, vertical, scale):
            group = result[key]
            group["targets"] += 1
            group["hits"] += int(index in matched)
            group["frames"] = 1
    return result


def reviewed_links(db, record, channel):
    """Associate existing reviewed crops with unambiguous boxes on this receipt only."""
    rows = db.execute("""SELECT id, provenance, label, revision FROM crops
        WHERE json_extract(provenance,'$.source')='approved-recording'
        AND json_extract(provenance,'$.session')=? ORDER BY id""",(record["source"],))
    items = [dict(id=k,provenance=json.loads(m),label=l,revision=v) for k,m,l,v in rows]
    conflicts, duplicates = review_groups(items,NAMES,db)
    excluded = set(duplicates) | {k for c in conflicts for k in c["ids"]}
    candidates = defaultdict(list)
    for item in items:
        meta = item["provenance"]
        if (item["id"] in excluded or item["label"] not in NAMES or
                meta.get("origin") not in ("instar-manual","instar-snapshot") or
                meta.get("channel") != channel or meta.get("timestamp_basis") != "received" or
                meta.get("captured_utc") != record["received"] or
                meta.get("frame_size") != record["frame_size"] or not meta.get("box")):
            continue
        overlaps = [iou(meta["box"],box) for box in record["targets"]]
        if max(overlaps,default=0) < .75 or sum(v >= .30 for v in overlaps) != 1:
            continue
        index = overlaps.index(max(overlaps))
        if "scene_revision" in meta and (meta["scene_revision"] != record["revision"] or
                meta.get("scene_number") != index+1 or meta["box"] != record["targets"][index]):
            continue
        candidates[index].append((item["label"],item["id"],item["revision"]))
    return {i:group[0] for i,group in candidates.items() if len(group)==1}


def linked_summary(entries):
    """Bound snapshot-only coverage. Never count a shared detection twice."""
    totals = {name:dict(hits=0,targets=0,missed=[],eligible=0,clear_eligible=0,small_misses=0,
                        larger_misses=0) for name in NAMES}
    keys = []
    joint = clear_joint = 0
    for version,links,record,boxes in entries:
        targets = record["targets"]
        matched = match(targets,boxes)
        keys.append([version,sorted(links.items()),boxes])
        joint += len(match([targets[i] for i in links],boxes))
        clear = clear_predictions(boxes)
        clear_joint += len(match([targets[i] for i in links],clear))
        width,height = record["frame_size"]
        for index,(name,crop,_) in links.items():
            item = totals[name]
            item["targets"] += 1
            item["eligible"] += any(iou(targets[index],p["box"]) >= .50 for p in boxes)
            item["clear_eligible"] += any(iou(targets[index],p["box"]) >= .50 for p in clear)
            if index in matched:
                item["hits"] += 1
            else:
                x,y,r,b = targets[index]
                small = 100*(r-x)*(b-y) < width*height
                item["small_misses" if small else "larger_misses"] += 1
                if len(item["missed"]) < 5:
                    item["missed"].append(crop)
    for item in totals.values():
        required = (7*item["targets"]+9)//10
        item["required"] = required
        item["shortfall"] = max(0,required-item["hits"])
    required = sum(c["required"] for c in totals.values())
    # Both constraints are necessary. Individual eligibility ignores collisions,
    # while the pooled maximum can put surplus hits on the wrong animals.
    minimum = max(required-joint, sum(max(0,c["required"]-c["eligible"]) for c in totals.values()))
    return dict(version=digest(keys), goats=totals, joint_max=joint, required=required,
                minimum_extra=minimum,clear_joint_max=clear_joint,
                fixed_extra=sum(c["shortfall"] for c in totals.values()),
                after_small=sum(max(0,c["shortfall"]-c["small_misses"]) for c in totals.values()),
                after_larger=sum(max(0,c["shortfall"]-c["larger_misses"]) for c in totals.values()))


def recover_boxes(db,record,report):
    """Read an intact legacy import from numbered automatic crops without modifying history."""
    count = report["proposals"]
    if (not 1 <= count <= 8 or report.get("inserted") != count or not report.get("processed")
            or "detections" in report or not record.get("frame_size")):
        return None
    rows = db.execute("""SELECT provenance FROM crops
        WHERE json_extract(provenance,'$.source')='approved-recording'
        AND json_extract(provenance,'$.session')=?
        AND json_extract(provenance,'$.origin')='instar-snapshot'
        AND json_extract(provenance,'$.detector')=?""",(record["source"],report["detector"]))
    recovered = {}
    w,h = record["frame_size"]
    for raw, in rows:
        meta = json.loads(raw)
        key = meta.get("track")
        box = meta.get("box")
        if (key in recovered or key not in {str(i+1) for i in range(count)}
                or meta.get("category") != "animal" or meta.get("proposal")
                or meta.get("channel") != report["channel"] or meta.get("timestamp_basis") != "received"
                or meta.get("captured_utc") != report["received"] or meta.get("queued_utc") != report["processed"]
                or meta.get("frame_size") != record["frame_size"] or type(meta.get("score")) not in (int,float)
                or not report["threshold"] <= meta["score"] <= 1
                or not isinstance(box,list) or len(box) != 4 or not all(type(v) is int for v in box)
                or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)):
            return None
        recovered[key] = dict(box=box,score=meta["score"])
    if len(recovered) == count:
        return [recovered[str(i+1)] for i in range(count)]
    return None


def audit(db, provisional=None):
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    result = {"scope": "operator" if provisional is None else "provisional", "split": "train",
              "iou": .50, "scored": 0, "missing_boxes": 0, "assisted": 0, "runs": []}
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
    comparisons = defaultdict(list)
    locations = defaultdict(list)
    linked = defaultdict(list)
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
            if provisional is None and record.get("received"):
                day = datetime.fromisoformat(record["received"]).astimezone(zone).date().isoformat()
                if db.execute("SELECT 1 FROM dataset_roles WHERE kind='day' AND identifier=? AND split='train'",
                              (day,)).fetchone():
                    result["missing_boxes"] += 1
            continue
        report = json.loads(row[0])
        if "received" in record and report["received"] != record["received"]:
            continue
        day = datetime.fromisoformat(report["received"]).astimezone(zone).date().isoformat()
        if not db.execute("SELECT 1 FROM dataset_roles WHERE kind='day' AND identifier=? AND split='train'",
                          (day,)).fetchone():
            continue
        base = report.get("detections")
        recovered = False
        if base is None and provisional is None and "crops" in tables:
            base = recover_boxes(db,record,report)
            recovered = base is not None
        if not isinstance(base, list) or report["proposals"] != len(base):
            result["missing_boxes"] += 1
            continue
        result["scored"] += 1
        result["assisted"] += int(record.get("assisted", False))
        backend = report.get("backend","backend unknown")
        if recovered:
            backend += " · recovered from crop records"
        key = report["detector"], backend, report["channel"], report["threshold"]
        version = digest([record,base]) if recovered else digest(record)
        baseline = scores(targets, base)
        if not recovered and "views" in report and record.get("frame_size"):
            row = view_comparison(record,report)
            comparisons[key].append((digest([record,report["views"]]),row))
        groups[key + (None,)].append((version, baseline, baseline))
        locations[key + (None,)].append(coverage(record, base))
        links = None
        if provisional is None and "crops" in tables and record.get("kind") == "operator scene review":
            links = reviewed_links(db,record,report["channel"])
            linked[key + (None,)].append((version,links,record,base))
        extra = report.get("comparison")
        if not recovered and extra and not extra["truncated"]:
            if links is not None:
                linked[key + (extra["threshold"],)].append((version,links,record,base+extra["extra"]))
            locations[key + (extra["threshold"],)].append(coverage(record, base+extra["extra"]))
            groups[key + (extra["threshold"],)].append((version, scores(targets, base+extra["extra"]), baseline))
    for (model, backend, channel, threshold, lower), frames in groups.items():
        totals = {k: sum(row[k] for _,row,_ in frames) for k in frames[0][1]}
        evidence = comparisons.get((model,backend,channel,threshold))
        if lower is None and evidence:
            valid = [row for _,row in evidence if row is not None]
            totals["views"] = dict(version=digest(sorted(v for v,_ in evidence)),
                                   rejected=len(evidence)-len(valid),
                                   **({k:sum(row[k] for row in valid) for k in valid[0]}
                                      if valid else {"frames":0}))
        located = [v for v in locations[model, backend, channel, threshold, lower] if v]
        if located:
            totals["sized_frames"] = len(located)
            totals["coverage"] = {
                key: {metric: sum(v[key][metric] for v in located) for metric in located[0][key]}
                for key in located[0]}
        entries = linked[model,backend,channel,threshold,lower]
        if entries:
            totals["linked"] = linked_summary(entries)
        if lower is not None:
            totals["paired_baseline"] = {"threshold": threshold, **{
                k: sum(row[k] for _,_,row in frames) for k in frames[0][1]}}
        result["runs"].append({"detector": model, "backend": backend, "channel": channel,
                               "threshold": threshold if lower is None else lower,
                               "scenes": digest(sorted(v for v,_,_ in frames)), **totals})
    return result


def paired_views(db, records, baseline, candidate):
    """Count gains and losses by target, including those truncated by the candidate."""
    if not baseline["detector"] or baseline["detector"] != candidate["detector"]:
        raise ValueError("Model mismatch")
    def index(rows):
        result = {r["source"]:r for r in rows}
        if not result or len(result) != len(rows):
            raise ValueError("Missing or duplicate receipts")
        return result
    refs = index(records)
    full, crop = index(baseline["frames"]), index(candidate["frames"])
    if refs.keys() != full.keys() or refs.keys() != crop.keys():
        raise ValueError("Different receipt sets")
    totals = {str(t):defaultdict(int) for t in (.2,.4)}
    zone = ZoneInfo("America/Denver")
    region = list(candidate["frames"][0]["region"])
    for key,record in refs.items():
        row = db.execute("""SELECT json_extract(report,'$.received') FROM snapshot_runs
            JOIN dataset_roles ON kind='session' AND identifier=checksum AND split='train'
            WHERE checksum=?""",(key,)).fetchone()
        if not row:
            raise ValueError("Expected training receipt")
        day = datetime.fromisoformat(row[0]).astimezone(zone).date().isoformat()
        if not db.execute("SELECT 1 FROM dataset_roles WHERE kind='day' AND identifier=? AND split='train'",
                          (day,)).fetchone():
            raise ValueError("Expected training day")
        targets = record["targets"]
        if record["state"] != ("complete" if targets else "empty"):
            raise ValueError("Incomplete annotations")
        x,y,r,b = crop[key]["region"]
        if (list(crop[key]["region"]) != region or not 0 <= x < r <= 1280 or not 0 <= y < b <= 720 or
                list(full[key].get("region",[0,0,1280,720])) != [0,0,1280,720]):
            raise ValueError("Invalid views")
        for a,c,d,e in targets:
            if not 0 <= a < d <= 1280 or not 0 <= c < e <= 720:
                raise ValueError("Invalid annotation")
        edges = {i for i,(a,c,d,e) in enumerate(targets) if a<x or c<y or d>r or e>b}
        for threshold,counts in totals.items():
            def hits(frame):
                return set(match(targets,[p for p in frame["predictions"] if p["score"] >= float(threshold)]))
            left,right = hits(full[key]),hits(crop[key])
            for name,group in (("all",set(range(len(targets)))),("edge",edges)):
                for outcome,subset in (("retained",left & right),("lost",left-right),
                                       ("gained",right-left),("missed_both",group-left-right)):
                    counts[name+"_"+outcome] += len(group & subset)
    return {"frames":len(refs), "region":region, "annotations":digest(records), "thresholds":totals}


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
    parser.add_argument("--pair", type=Path, nargs=2, metavar=("FULL", "CROP"))
    args = parser.parse_args()
    if args.pair and not args.provisional:
        parser.error("--pair requires --provisional")
    path = ROOT / json.loads(args.config.read_text())["database"]
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        records = json.loads(args.provisional.read_text()) if args.provisional else None
        result = (paired_views(db, records, *(json.loads(p.read_text()) for p in args.pair))
                  if args.pair else audit(db, records))
        print(json.dumps(result, indent=2))
