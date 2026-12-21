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
from regions import iou, suppress
from scene_audit import scores, clear_predictions, discrepancies
from view_evidence import verified_views, Candidate, export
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


def interior_additions(report, size):
    """Require exact reconstruction of both stored lists before using source tiles."""
    if verified_views(report,size) is None:
        return None
    comparison = report.get("comparison") or {}
    if (comparison.get("threshold") != .30 or comparison.get("truncated") is not False
            or report.get("proposals") != len(report["detections"])):
        return None
    candidates = [Candidate(tuple(p["box"]),p["score"],i)
                  for i,view in enumerate(report["views"]) for p in view["predictions"]]
    kept = suppress(candidates)
    weak = [p for p in kept if p.score < .40]
    if export(weak) != comparison.get("extra"):
        return None
    base = report["detections"]
    selected = isolated(base,comparison["extra"])[len(base):]
    frame = (0,0,*size)
    output = list(base)
    for candidate,item in zip(weak,comparison["extra"],strict=True):
        if item not in selected:
            continue
        tile = report["views"][candidate.origin]["region"]
        if all(edge==outer or abs(value-edge)>2
               for value,edge,outer in zip(candidate.box,tile,frame,strict=True)):
            output.append(item)
    return output


def small_targets(targets, report, size):
    """Compare small targets at each stage on a reconstructed pair of view logs."""
    w,h = size
    indices = {i for i,(x,y,r,b) in enumerate(targets) if 100*(r-x)*(b-y)<w*h}
    raw = [item for view in report["views"] for item in view["predictions"]]
    strong = report["detections"]
    combined = strong+report["comparison"]["extra"]
    stats = Counter(small_targets=len(indices),small_scenes=int(bool(indices)))
    for key,items in (("strong",strong),("combined",combined),("before_suppression",raw)):
        # Keep larger animals in the assignment so a merged prediction earns one match.
        stats["small_"+key] = len(indices.intersection(match(targets,items)))
    for i in indices:
        peak = max((iou(targets[i],p["box"]) for p in raw),default=0)
        reason = "disjoint" if peak==0 else "below_iou" if peak<.5 else "eligible"
        stats["small_"+reason] += 1
        if peak>=.5 and not any(iou(targets[i],p["box"])>=.5 for p in combined):
            stats["small_lost_all_eligible"] += 1
    return stats


def individual_hits(targets,boxes):
    """Annotation-based diagnostic only. Exclude possible merges before rematching."""
    clear = clear_predictions(boxes)
    merges = discrepancies(targets,clear)["merges"]
    return set(match(targets,[p for p in clear if p["box"] not in merges]))


def audit(db, drafts=None, *, by_day=False, verify_extras=False):
    if drafts is None:
        records = (json.loads(raw) for raw, in db.execute("""
            SELECT record FROM scene_reviews JOIN
            (SELECT session,MAX(revision) AS revision FROM scene_reviews GROUP BY session)
            USING(session,revision) JOIN dataset_roles ON kind='session'
            AND identifier=session AND split='train' ORDER BY session"""))
    else:
        records = drafts
    groups = {}
    rejected = 0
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
        if verify_extras:
            interior = interior_additions(report,record["frame_size"])
            if interior is None:
                rejected += 1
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
        versions.append(digest([record,report] if verify_extras else [record,base,extra]))
        counts["frames"] += 1
        counts["targets"] += len(targets)
        counts["replacements"] += sum(x is not y for x,y in zip(base,candidate))
        before = set(match(targets,base))
        clear_before = set(match(targets,clear_predictions(base)))
        singles = individual_hits(targets,base)
        variants = dict(original=base,expanded=candidate,all=base+extra,
                        isolated=additions,fallback=base or additions)
        if verify_extras:
            counts.update(small_targets(targets,report,record["frame_size"]))
            variants["interior"] = interior
        for label,boxes in variants.items():
            individual = individual_hits(targets,boxes)
            counts[label+"_individual"] += len(individual)
            counts[label+"_individual_gained"] += len(individual-singles)
            counts[label+"_individual_lost"] += len(singles-individual)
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
    runs = []
    for key,(counts,versions) in groups.items():
        row = dict(detector=key[0],backend=key[1],channel=key[2],
                   version=digest(sorted(versions)),**counts)
        if by_day:
            row["day"] = key[3]
        runs.append(row)
    result = dict(scope="operator" if drafts is None else "provisional",runs=runs)
    if verify_extras:
        result["excluded_view_replays"] = rejected
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--provisional",type=Path)
    mode.add_argument("--nested",action="store_true")
    parser.add_argument("--verify-extras",action="store_true",help="Require paired view reconstruction and test interior proposals")
    parser.add_argument("--by-day",action="store_true")
    parser.add_argument("--config",type=Path,default=Path("config.json"))
    args = parser.parse_args()
    path = Path(json.loads(args.config.read_text())["database"]).resolve()
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        if args.nested:
            if args.by_day or args.verify_extras:
                parser.error("View reconstruction and daily grouping require a scene audit")
            result = nested_audit(db)
        else:
            drafts = json.loads(args.provisional.read_text()) if args.provisional else None
            result = audit(db,drafts,by_day=args.by_day,verify_extras=args.verify_extras)
        print(json.dumps(result,indent=2))
