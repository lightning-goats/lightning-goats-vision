"""Offline first-frame merge warnings from simultaneous views of one training receipt."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from identity import IdentityGate, Observation
from identity_replay import STEP_MS
from recognition import digest
from scene_audit import paired_views, scores
from tracking import Detection, Tracker, spans_pair


def classify(primary, alternatives):
    """Require independent boxes in a single other view. Never pool repeated views."""
    return Detection(tuple(primary), composite=any(spans_pair(primary, boxes) for boxes in alternatives))


def episode(item):
    """Replay ten identical detections with the alternate cue available only on entry."""
    gate = IdentityGate(["Nova"])
    tracker = Tracker()
    visible = 0
    for tick in range(10):
        observation = item if tick == 0 else Detection(item.box)
        match, = tracker.step(0,tick,[observation])
        shown = gate.update(0,tick,[Observation(match.track,{"Nova":.96},match.obstructed)])
        visible += bool(shown)
    return visible*STEP_MS


def inspect_frame(targets, views, cutoff=.40):
    """Count detector outputs, not unique animals. Truth is used for scoring only."""
    eligible = [[p["box"] for p in view["predictions"] if p["score"] >= cutoff] for view in views]
    events = []
    for index, boxes in enumerate(eligible):
        others = eligible[:index] + eligible[index+1:]
        for number,box in enumerate(boxes):
            item = classify(box,others)
            possible = bool(scores(targets,[{"box":box}])["possible_merges"])
            events.append(dict(view=index, number=number, possible=possible,
                               warned=item.composite, eligible_ms=episode(item)))
    return events


def audit(db, records, full, pen, tiles=None, *, reviewed=False):
    # Enforce frozen sessions and training days before examining any proposals.
    paired_views(db,records,full,pen)
    all_sources = {r["source"] for r in records}
    if reviewed:
        selected = []
        for draft in records:
            row = db.execute("SELECT record FROM scene_reviews WHERE session=? ORDER BY revision DESC LIMIT 1",
                             (draft["source"],)).fetchone()
            if row:
                record = json.loads(row[0])
                if record["state"] == "unreviewed":
                    continue
                if (record["state"] != ("complete" if record["targets"] else "empty")
                        or record["kind"] != "operator scene review" or record["source"] != draft["source"]
                        or record["frame_size"] != [1280,720]):
                    raise ValueError("Inconsistent review")
                selected.append(record)
        records = selected
    by_source = {r["source"]:r for r in records}
    cropped = {r["source"]:r for r in pen["frames"]}
    events = []
    for frame in full["frames"]:
        key = frame["source"]
        if key not in by_source:
            continue
        record = by_source[key]
        if reviewed:
            stamp = db.execute("SELECT json_extract(report,'$.received') FROM snapshot_runs WHERE checksum=?",
                               (key,)).fetchone()[0]
            if stamp != record["received"]:
                raise ValueError("Mismatched review timestamp")
        for event in inspect_frame(record["targets"],[frame,cropped[key]]):
            events.append(dict(source=key,**event))
    if tiles is not None:
        if (tiles["source"] not in all_sources or tiles["detector"] != full["detector"]
                or tiles["baseline_confirmed"] is not True or len(tiles["views"]) != 5):
            raise ValueError("Unmatched tile report")
    if tiles is not None and tiles["source"] in by_source:
        key = tiles["source"]
        record = by_source[key]
        for event in inspect_frame(record["targets"],tiles["views"]):
            events.append(dict(source=key,tiles=True,**event))
    counts = Counter(("possible" if row["possible"] else "other") +
                     ("_warned" if row["warned"] else "_clear") for row in events)
    return dict(annotations=digest(records),frames=len(records),scope="reviewed" if reviewed else "draft",
                outputs=len(events),counts=counts,events=events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("annotations","full","pen"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--tiles",type=Path)
    parser.add_argument("--reviewed",action="store_true",help="Score only the latest complete operator reviews")
    parser.add_argument("--config",type=Path,default=Path(__file__).resolve().with_name("config.json"))
    args = parser.parse_args()
    path = args.config.resolve().parent / json.loads(args.config.read_text())["database"]
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        result = audit(db,*(json.loads(f.read_text()) for f in (args.annotations,args.full,args.pen)),
                       tiles=json.loads(args.tiles.read_text()) if args.tiles else None,reviewed=args.reviewed)
        print(json.dumps(result))
