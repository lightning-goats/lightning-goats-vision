"""Explore possible clipping at tile boundaries on saved training predictions only."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
from zoneinfo import ZoneInfo
import json
from pathlib import Path
import sqlite3

from detector_audit import match
from recognition import digest
from regions import iou
from scene_audit import scores, clear_predictions
from tracking import MAX_ANIMALS
from snapshot_archive import training_scene


def expand(boxes, extras, size):
    """Replace only uniquely contained edge fragments. Never use annotations for selection."""
    w,h = size
    def crosses(box,other):
        x,y,r,b = box
        a,c,d,e = other
        common = max(0,min(r,d)-max(a,x))*max(0,min(b,e)-max(c,y))
        if common < .90*(r-x)*(b-y) or (d-a)*(e-c)<1.5*(r-x)*(b-y):
            return False
        # detection.views starts the second tile at one third of each dimension.
        return (abs(x-w//3)<=2 and a<x-2 or abs(y-h//3)<=2 and c<y-2 or
                abs(r-(w-w//3))<=2 and d>r+2 or abs(b-(h-h//3))<=2 and e>b+2)
    result = []
    for p in boxes:
        candidates = [q for q in extras if crosses(p["box"],q["box"]) and
                      all(iou(q["box"],other["box"])<.10 and not crosses(other["box"],q["box"])
                          for other in boxes if other is not p)]
        result.append(candidates[0] if len(candidates)==1 else p)
    return result


def nested_pairs(boxes, size):
    """Flag a strong fragment and one larger, stronger, isolated companion."""
    result = []
    for i,small in enumerate(boxes):
        others = [p for p in boxes if p is not small]
        candidates = [p for p in others if p["score"]>small["score"] and
                      expand([small],[p],size)[0] is p]
        if len(candidates)!=1:
            continue
        large, = candidates
        if any(max(iou(p["box"],b["box"]) for b in (small,large))>=.10
               for p in others if p is not large):
            continue
        result.append((i,boxes.index(large)))
    return result


def nested_audit(db):
    """Compare training-only flags against separately reviewed crop labels."""
    from crop_queue import assignments, recording_role
    from recognition import NAMES
    roles = assignments(db)
    counts = Counter()
    versions = []
    cases = []
    for session,raw in db.execute("""SELECT checksum,report FROM snapshot_runs JOIN dataset_roles
            ON identifier=checksum AND kind='session' AND split='train' ORDER BY checksum"""):
        report = json.loads(raw)
        boxes = report.get("detections")
        if (report.get("backend")!="cuda" or report.get("threshold")!=.4 or report.get("channel")!=13
                or not isinstance(boxes,list) or len(boxes)!=report.get("proposals") or
                not training_scene(db,dict(session=session,received=report["received"]),
                                   dict(source=session,received=report["received"]))):
            continue
        counts["receipts"]+=1
        counts["boxes"]+=len(boxes)
        versions.append(digest([session,report["detector"],boxes]))
        pairs = nested_pairs(boxes,(1280,720))
        if not pairs:
            continue
        labels = {}
        for key,meta,label,rev in db.execute("""SELECT id,provenance,label,revision FROM crops
                WHERE json_extract(provenance,'$.session')=?""",(session,)):
            m = json.loads(meta)
            if (m.get("origin")!="instar-snapshot" or m.get("proposal") or m.get("channel")!=13
                    or m["captured_utc"]!=report["received"] or m.get("frame_size")!=[1280,720]
                    or recording_role(dict(id=key,provenance=m),roles)[0]!="train"):
                continue
            labels[tuple(m["box"])] = (key,label,rev)
        for a,b in pairs:
            counts["pairs"]+=1
            first,second = [labels.get(tuple(boxes[i]["box"])) for i in (a,b)]
            state = "unresolved"
            if first and second and first[1] in NAMES and second[1] in NAMES:
                state = "same_name" if first[1]==second[1] else "different_names"
            counts[state]+=1
            versions.append(digest([session,a,b,first,second]))
            cases.append(dict(session=session,small=a,large=b,state=state))
    return dict(counts=dict(counts),selection=digest(versions),cases=cases)


def isolated(base, extra):
    """Only add disjoint proposals. Reject both members of any ambiguous pair."""
    kept = [p for i,p in enumerate(extra)
            if not any(iou(p["box"],q["box"]) > 0 for q in base)
            and not any(i != j and iou(p["box"],q["box"]) > 0 for j,q in enumerate(extra))]
    if len(base)+len(kept) > MAX_ANIMALS:
        return base
    return base+kept


def audit(db, drafts=None, *, by_day=False):
    if drafts is None:
        records = (json.loads(raw) for raw, in db.execute("""
            SELECT record FROM scene_reviews JOIN
            (SELECT session,MAX(revision) AS revision FROM scene_reviews GROUP BY session)
            USING(session,revision) JOIN dataset_roles ON kind='session'
            AND identifier=session AND split='train' ORDER BY session"""))
    else:
        records = drafts
    groups = {}
    seen = set()
    for record in records:
        key = record["source"]
        if key in seen:
            raise ValueError("Duplicate receipt")
        seen.add(key)
        if (record["state"] not in ("complete","empty") or
                (drafts is None and record.get("kind")!="operator scene review") or
                not training_scene(db,dict(session=key,received=record["received"]),record)):
            continue
        row = db.execute("SELECT report FROM snapshot_runs WHERE checksum=?",(key,)).fetchone()
        if not row:
            continue
        report = json.loads(row[0])
        comparison = report.get("comparison") or {}
        if (report.get("received")!=record["received"] or report.get("threshold")!=.40 or
                comparison.get("threshold")!=.30 or comparison.get("truncated") is not False or
                not isinstance(report.get("detections"),list) or len(report["detections"])!=report["proposals"]):
            continue
        group = (report["detector"],report["backend"],report["channel"])
        if by_day:
            local = datetime.fromisoformat(record["received"]).astimezone(ZoneInfo("America/Denver"))
            group += (local.date().isoformat(),)
        counts,versions = groups.setdefault(group,(Counter(),[]))
        targets,base = record["targets"],report["detections"]
        extra = comparison["extra"]
        additions = isolated(base,extra)
        counts["empty"] += int(not targets)
        counts["assisted"] += int(bool(record.get("assisted")))
        candidate = expand(base,extra,record["frame_size"])
        versions.append(digest([record,base,extra]))
        counts["frames"] += 1
        counts["targets"] += len(targets)
        counts["replacements"] += sum(x is not y for x,y in zip(base,candidate))
        before = set(match(targets,base))
        clear_before = set(match(targets,clear_predictions(base)))
        for label,boxes in (("original",base),("expanded",candidate),("all",base+extra),
                            ("isolated",additions),("fallback",base or additions)):
            clear = set(match(targets,clear_predictions(boxes)))
            counts[label+"_boxes"] += len(boxes)
            counts[label+"_clear_gained"] += len(clear-clear_before)
            counts[label+"_clear_lost"] += len(clear_before-clear)
            hits = set(match(targets,boxes))
            counts[label+"_hits"] += len(hits)
            counts[label+"_gained"] += len(hits-before)
            counts[label+"_lost"] += len(before-hits)
            for metric,value in scores(targets,boxes).items():
                if metric in ("unmatched","possible_merges","disjoint_predictions","clear_hits","empty_detections"):
                    counts[label+"_"+metric] += value
    return dict(scope="operator" if drafts is None else "provisional",runs=[
        dict(detector=k[0],backend=k[1],channel=k[2],version=digest(sorted(v)),**({"day":k[3]} if by_day else {}),**c)
        for k,(c,v) in groups.items()])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--provisional",type=Path)
    mode.add_argument("--nested",action="store_true")
    parser.add_argument("--by-day",action="store_true")
    parser.add_argument("--config",type=Path,default=Path("config.json"))
    args = parser.parse_args()
    path = Path(json.loads(args.config.read_text())["database"]).resolve()
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        print(json.dumps(nested_audit(db) if args.nested else audit(db,json.loads(args.provisional.read_text()) if args.provisional else None,by_day=args.by_day),indent=2))
