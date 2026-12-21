"""Replay cached, private detections against one provisionally marked animal."""

from clip_timing import aligned
import argparse
import json
from pathlib import Path
from statistics import median

from identity import IdentityGate, Observation
from regions import iou
from tracking import Detection, Tracker, MAX_ANIMALS
from dataclasses import replace

METHODS = ("overlap", "motion", "appearance")


def gate_timing(samples, end_ms, delay_ms):
    """An optimistic scripted score for the selected reference only. No identity model."""
    gate = IdentityGate(["target"])
    shown = []
    visible_ms = 0
    for tick, (stamp, epoch, track, blocked) in enumerate(samples):
        evidence = [] if track is None else [Observation(track, {"target": .96}, blocked)]
        allowed = gate.update(epoch, tick, evidence)
        if not allowed:
            continue
        shown.append(stamp)
        until = samples[tick+1][0]+delay_ms if tick+1 < len(samples) else end_ms
        visible_ms += max(0, min(end_ms, until, stamp+650)-(stamp+delay_ms))
    return {"eligible_at_ms":shown, "visible_ms":visible_ms, "unnamed_ms":end_ms-visible_ms}


def bridge_once(tracker, clean, observations, matches, weak):
    """Offline only. Extend a unique previous strong track without issuing a match."""
    if len(weak) > MAX_ANIMALS:
        return []
    assigned = {m.track for m in matches}
    updates = {}
    for proposal in weak:
        box = tuple(proposal["box"])
        a,b,c,d = box
        if not (.2 <= proposal["score"] < .4 and 0 <= a < c <= 1920 and 0 <= b < d <= 1080):
            raise ValueError("Invalid weak proposal")
        if any(iou(box, item.box) >= .1 for item in observations):
            continue
        nearby = [key for key,t in tracker.tracks.items() if iou(box,t.box) >= .1]
        if len(nearby) != 1:
            continue
        key = nearby[0]
        track = tracker.tracks[key]
        if (key in clean and key not in assigned and track.tick == tracker.tick-1
                and iou(box,track.box) >= .5):
            updates.setdefault(key, []).append(box)
    accepted = []
    for key, candidates in updates.items():
        if len(candidates) == 1:
            tracker.tracks[key] = replace(tracker.tracks[key], box=candidates[0], tick=tracker.tick)
            accepted.append(key)
    return accepted


def replay(frames, boxes, method, *, dropped=(), cut=None, stride=1, start=0, bridge=False, arrival_margin=0.):
    tracker = Tracker(method,arrival_margin=arrival_margin)
    clean = set()
    bridges = []
    previous = None
    last_seen = None
    events = []
    overlaps = []
    sequence = []
    blocked = 0
    samples = []
    for tick, index in enumerate(range(start, len(frames), stride)):
        frame = frames[index]
        stamp = round(frame["timestamp"]*1000)
        epoch = int(cut is not None and index >= cut)
        items = [] if index in dropped else frame["items"]
        observations = [Detection(tuple(item["box"]), tuple(item["appearance"])) for item in items]
        tracks = tracker.step(epoch, tick, observations)
        if bridge and index not in dropped:
            for key in bridge_once(tracker, clean, observations, tracks, frame["weak"]):
                bridges.append({"index":index, "track":key,
                                "on_reference":iou(tracker.tracks[key].box,boxes[index]) >= .5})
        clean = {m.track for m in tracks if not m.obstructed}
        overlap, choice = max(((iou(boxes[index], item.box), n) for n,item in enumerate(observations)),
                              default=(0., None))
        if overlap < .50:
            samples.append((stamp,epoch,None,True))
            sequence.append(None)
            continue
        selected = tracks[choice]
        samples.append((stamp,epoch,selected.track,selected.obstructed))
        blocked += int(selected.obstructed)
        sequence.append(selected.track)
        overlaps.append(overlap)
        if previous is not None and (previous != (epoch,selected.track) or last_seen != tick-1):
            events.append({"index":index, "missing":tick-last_seen-1,
                           "reset":previous[0] != epoch, "new_id":previous[1] != selected.track})
        previous = (epoch,selected.track)
        last_seen = tick
    return {"bridges":bridges, "observations":len(sequence), "matches":len(overlaps), "blocked":blocked,
            "changes":sum(e["new_id"] and not e["reset"] for e in events),
            "median_iou":round(median(overlaps),3) if overlaps else None,
            "minimum_iou":round(min(overlaps),3) if overlaps else None,
            "sequence":sequence, "events":events,
            "scripted_gate":{str(ms):gate_timing(samples,round(frames[-1]["timestamp"]*1000),ms)
                             for ms in (0,180)}}


def compare(report, anchors):
    if report["status"] != "measured" or report["source"] != anchors["source"] or report["hz"] != 5:
        raise ValueError("Expected the completed matching 5 Hz report")
    frames = report["frames"]
    width,height=report.get("frame_size",(1920,1080))
    if (width,height) not in ((1920,1080),(1280,720)):
        raise ValueError("Unexpected frame dimensions")
    boxes = anchors["boxes"]
    if not 12 <= len(frames) == len(boxes) <= 30:
        raise ValueError("Expected a complete annotated sequence")
    for index,(frame, box) in enumerate(zip(frames,boxes)):
        if not aligned(index,round(frame["timestamp"]*1000)):
            raise ValueError("Misaligned timestamp")
        a,b,c,d = box
        for item in frame["items"]+frame.get("weak",[]):
            x,y,r,v=item["box"]
            if not (0<=x<r<=width and 0<=y<v<=height):
                raise ValueError("Invalid recorded proposal")
        if not 0 <= a < c <= width or not 0 <= b < d <= height:
            raise ValueError("Invalid reference rectangle")
    mid = len(frames)//2
    cases = {"observed":{}, "one_hz":{"stride":5}, "two_misses":{"dropped":(mid-1,mid)},
             "three_misses":{"dropped":(mid-1,mid,mid+1)}, "new_epoch":{"cut":mid}}
    if report.get("proposal_floor") == .2 and report.get("threshold") == .4:
        cases["weak_continuation"] = {"bridge":True}
    cases.update({f"one_hz_offset_{i}":{"stride":5,"start":i} for i in range(1,5)})
    return {name:{method:replay(frames, boxes, method, **options) for method in METHODS}
            for name,options in cases.items()}


def timeline(report, results):
    """Project only timestamps, anonymous IDs and scripted eligibility into the review table."""
    titles = {"observed":"Recorded sequence at 5 Hz",
              "two_misses":"Replay with two extra misses",
              "three_misses":"Replay with three extra misses",
              "new_epoch":"Replay with a camera cut"}
    scenarios = []
    for key, title in titles.items():
        scenarios.append((title, results[key], report["frames"]))
    for phase in range(5):
        key = "one_hz" if not phase else f"one_hz_offset_{phase}"
        scenarios.append((f"1 Hz replay starting at {(phase+.5)/5:.1f} s", results[key], report["frames"][phase::5]))
    cases = []
    for title, methods, frames in scenarios:
        allowed = methods["motion"]["scripted_gate"]["180"]["eligible_at_ms"]
        rows = []
        for index, frame in enumerate(frames):
            stamp = round(frame["timestamp"]*1000)
            rows.append([stamp, *(methods[m]["sequence"][index] for m in METHODS), stamp in allowed])
        cases.append({"title":title, "rows":rows})
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("anchors", type=Path)
    parser.add_argument("--timeline", action="store_true", help="Only anonymous dashboard table rows")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    results = compare(report, json.loads(args.anchors.read_text()))
    print(json.dumps(timeline(report, results) if args.timeline else results, indent=2))
