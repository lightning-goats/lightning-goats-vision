"""Verify a private reader trace and compare anonymous tracks without detector calls."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from tracking import Detection, Tracker, MAX_ANIMALS, overlapping


def verify(report, days):
    day = report.get("training_day")
    zone = ZoneInfo("America/Denver")
    if (not day or days.get(day)!="train" or report["status"]!="measured"
            or not report["reader_stopped"] or not report["detector"]["tracking"]):
        raise ValueError("Expected a completed training trace")
    for k in ("started","finished"):
        when = datetime.fromisoformat(report[k])
        if when.tzinfo is None or when.astimezone(zone).date().isoformat()!=day:
            raise ValueError("Changed day")
    rows = report["detections"]
    if not 1<=len(rows)<=601 or report["detector"]["samples"]!=len(rows):
        raise ValueError("Invalid sample count")
    tick = frame = 0
    for row in rows:
        geo = row["geometry"]
        boxes = geo["proposals"]
        if (geo["truncated"] is not False or not isinstance(boxes,list)
                or len(boxes)>MAX_ANIMALS or len(boxes)!=row["at_20"]
                or type(geo["tick"])!=int or geo["tick"]<=tick
                or type(row["frame"])!=int or row["frame"]<=frame):
            raise ValueError("Incomplete or unordered trace")
        if row["expired"] and boxes:
            raise ValueError("Expired geometry")
        for p in boxes:
            x,y,u,v = p["box"]
            if (not all(type(k)==int for k in p["box"]) or not 0<=x<u<=1280 or not 0<=y<v<=720
                    or type(p["score"]) not in (float,int) or not .2<=p["score"]<=1
                    or type(p["warned"])!=bool):
                raise ValueError("Invalid proposal")
        if sum(p["score"]>=.4 for p in boxes)!=row["proposals"]:
            raise ValueError("Missing strong proposal")
        tick,frame = geo["tick"],row["frame"]
    return rows


def replay(rows, threshold=.4, method="motion", *, arrival_margin=0.):
    tracker = Tracker(method,arrival_margin=arrival_margin)
    counts = Counter()
    visits = Counter()
    events = []
    previous = set()
    prior_tick = 0
    for row in rows:
        geo = row["geometry"]
        tick = geo["tick"]
        selected = [p for p in geo["proposals"] if p["score"]>=threshold]
        matches = tracker.step("private",tick,[Detection(tuple(p["box"]),composite=p["warned"])
                                               for p in selected])
        if threshold==.4 and method=="motion":
            if arrival_margin:
                if ([item["id"] for item in row["tracks"]] != [m.track for m in matches]
                        or any(item["blocked"] and not m.obstructed
                               for item,m in zip(row["tracks"],matches,strict=True))):
                    raise ValueError("Changed anonymous assignment or removed hold")
            elif row["tracks"]!=[dict(id=m.track,blocked=m.obstructed) for m in matches]:
                raise ValueError("Recorded assignment did not replay")
        ids = {m.track for m in matches}
        visits.update(ids)
        if tick!=prior_tick+1:
            previous.clear()
        counts.update(dict(samples=1,empty=int(not ids),multiple=int(len(ids)>1),
                           overlaps=int(bool(overlapping([p["box"] for p in selected]))),
                           observations=len(matches),blocked=sum(m.obstructed for m in matches),
                           consecutive=len(previous&ids),warnings=sum(p["warned"] for p in selected)))
        previous,prior_tick = ids,tick
        events.append(dict(frame=row["frame"],tracks=[
            dict(box=p["box"],track=m.track,blocked=m.obstructed)
            for p,m in zip(selected,matches,strict=True)]))
    return dict(counts=dict(counts,tracks=len(visits),repeated=sum(v>1 for v in visits.values())),
                events=events)


def compare(report, days):
    rows = verify(report,days)
    return {str(level):{method:replay(rows,level,method)["counts"] for method in ("motion","overlap")}
            for level in (.4,.2)}


def score(events, samples):
    from detector_audit import match
    from scene_audit import discrepancies
    index = {event["frame"]:event["tracks"] for event in events}
    counts = Counter()
    details = []
    last = 0
    for sample in samples:
        seq = sample["frame"]
        if seq<=last or seq not in index:
            raise ValueError("Unknown or unordered reference frame")
        last = seq
        targets = sample["boxes"]
        if not 1<=len(targets)<=MAX_ANIMALS:
            raise ValueError("Expected foreground targets")
        for box in targets:
            x,y,u,v = box
            if not all(type(n)==int for n in box) or not (0<=x<u<=1280 and 0<=y<v<=720):
                raise ValueError("Invalid reference")
        proposals = index[seq]
        merges = discrepancies(targets,proposals)["merges"]
        clear = [p for p in proposals if not p["blocked"]]
        eligible = [p for p in clear if p["box"] not in merges]
        risky = [p["track"] for p in clear if p["box"] in merges]
        matched = match(targets,proposals)
        counts.update(dict(frames=1,targets=len(targets),detections=len(proposals),
                           hits=len(matched),unmatched=len(proposals)-len(matched),
                           possible_merges=len(merges),unblocked_merges=len(risky),
                           clear_single_hits=len(match(targets,eligible))))
        details.append(dict(frame=seq,tracks=[proposals[matched[i]]["track"] if i in matched else None
                                              for i in range(len(targets))],risky=risky))
    if not details:
        raise ValueError("Missing references")
    return dict(counts=dict(counts),details=details)


def audit(raw, reference, days):
    if reference["source"]!=sha256(raw).hexdigest() or reference["scope"]!="provisional foreground":
        raise ValueError("Wrong foreground reference")
    rows = verify(json.loads(raw),days)
    return {str(t):score(replay(rows,t)["events"],reference["samples"]) for t in (.4,.2)}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--foreground",type=Path)
    args = parser.parse_args()
    days = json.loads((Path(__file__).resolve().parent/"local/recording-days.json").read_text())
    if args.foreground:
        print(json.dumps(audit(args.report.read_bytes(),json.loads(args.foreground.read_text()),days)))
    else:
        print(json.dumps(compare(json.loads(args.report.read_text()),days),indent=2))
