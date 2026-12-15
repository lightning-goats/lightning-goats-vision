"""Evaluate anonymous association and the identity gate at five updates per second."""

from collections import Counter
import json

from identity import IdentityGate, Observation
from identity_replay import NAMES, STEP_MS
from tracking import Detection, Tracker


def scenarios():
    cases = {}
    for action in ("cross", "turn-back", "brief-loss", "camera-cut", "crowd"):
        frames = []
        for tick in range(20):
            epoch = int(action == "camera-cut" and tick >= 10)
            points = []
            for index in range(5 if action == "crowd" else 2):
                if action == "brief-loss" and index == 0 and tick in (9, 10):
                    continue
                x = 120 + (tick if action != "turn-back" else min(tick, 19-tick)) * 24
                if index == 1:
                    x = 696-x
                y = 150 + 6*index
                if action == "crowd":
                    x = 348 + (index-2) * (128 - 12 * min(tick, 19-tick))
                if epoch:
                    x = 696-x
                # Similar appearance and a small, deterministic measurement error.
                feature = .25 + .07*index + ((tick+index)%3-1)*.01
                points.append((NAMES[index], Detection((x-36, y-31, x+36, y+31), (feature,))))
            frames.append((epoch, sorted(points, key=lambda p: p[1].box)))
        cases[action] = frames
    return cases


def evaluate(frames, method):
    tracker = Tracker(method)
    gate = IdentityGate(NAMES)
    previous = {}
    previous_epoch = None
    counts = Counter()
    events = []
    lost = {}
    seen = set()
    delays = []
    for tick, (epoch, points) in enumerate(frames):
        if epoch != previous_epoch:
            previous.clear()
        previous_epoch = epoch
        matches = tracker.step(epoch, tick, [item for _,item in points])
        # Identity observations are scripted separately. Tracker never sees a name.
        observations = [Observation(match.track, {goat: .96}, match.obstructed)
                        for (goat,_),match in zip(points, matches)]
        shown = gate.update(epoch, tick, observations)
        counts["duplicate_frames"] += int(len(shown) != len(set(shown.values())))
        correct = set()
        for (goat,_), match in zip(points, matches):
            counts["visible"] += 1
            label = shown.get(match.track)
            counts["unnamed"] += int(label is None)
            counts["wrong"] += int(label is not None and label != goat)
            if label == goat:
                correct.add(goat)
            if goat in previous and match.track != previous[goat]:
                counts["changes"] += 1
                events.append({"tick": tick, "name": goat, "old": previous[goat], "new": match.track})
            previous[goat] = match.track
        for name in seen - correct:
            lost.setdefault(name, tick)
        for name in sorted(correct & lost.keys()):
            delays.append(STEP_MS * (tick-lost.pop(name)))
        seen.update(correct)
    return {"association_changes": counts["changes"], "visible": counts["visible"],
            "unnamed_ms": counts["unnamed"]*STEP_MS, "wrong_ms": counts["wrong"]*STEP_MS,
            "duplicates": counts["duplicate_frames"], "reacquire_ms": delays,
            "unrecovered": sorted(lost), "changes": events}


def compare():
    return {case: {method: evaluate(frames, method) for method in ("overlap", "motion", "appearance")}
            for case, frames in scenarios().items()}


if __name__ == "__main__":
    print(json.dumps({"source": "synthetic", "cadence_ms": STEP_MS, "results": compare()}, indent=2))
