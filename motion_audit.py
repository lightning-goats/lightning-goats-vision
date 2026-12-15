"""Replay cached, private detections against one provisionally marked animal."""

import argparse
import json
from pathlib import Path
from statistics import median

from identity import IdentityGate, Observation
from regions import iou
from tracking import Detection, Tracker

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


def replay(frames, boxes, method, *, dropped=(), cut=None, stride=1, start=0):
    tracker = Tracker(method)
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
    return {"observations":len(sequence), "matches":len(overlaps), "blocked":blocked,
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
    boxes = anchors["boxes"]
    if not 12 <= len(frames) == len(boxes) <= 30:
        raise ValueError("Expected a complete annotated sequence")
    for index,(frame, box) in enumerate(zip(frames,boxes)):
        if not -.001 <= frame["timestamp"]-(index+.5)/5 <= .04:
            raise ValueError("Misaligned timestamp")
        a,b,c,d = box
        if not 0 <= a < c <= 1920 or not 0 <= b < d <= 1080:
            raise ValueError("Invalid reference rectangle")
    mid = len(frames)//2
    cases = {"observed":{}, "one_hz":{"stride":5}, "two_misses":{"dropped":(mid-1,mid)},
             "three_misses":{"dropped":(mid-1,mid,mid+1)}, "new_epoch":{"cut":mid}}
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
