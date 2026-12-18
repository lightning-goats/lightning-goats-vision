"""Offline scale controls with known identities and deliberately ambiguous detections."""
import json

from identity import IdentityGate, Observation
from scale_replay import ScaleVeto
from tracking import Detection, Tracker

CASES = ("approach", "retreat", "turn", "wide-merge", "uniform-merge", "unchanged-merge", "gradual-merge")
POLICIES = {"original": None, "area": 1., "aspect": 1.25, "perspective": 1.}


def frames(case, hz):
    """Fixed projected center. No occlusion clues or second detection before a merge."""
    if case not in CASES or hz not in (1, 5):
        raise ValueError("Unknown scenario or cadence")
    for tick in range(13*hz):
        time = tick / hz
        mixed = "merge" in case and 4 <= time < 10
        if case == "gradual-merge":
            mixed = 4 < time < 10
        depth = 6.
        width, height = 80, 60
        if case in ("approach", "retreat", "gradual-merge"):
            progress = min(3., max(0., time-4))
            depth = 6-1.5*progress if case != "retreat" else 1.5+1.5*progress
        elif (case == "turn" and 4 <= time < 10) or (case == "wide-merge" and mixed):
            width = 180
        elif case == "uniform-merge" and mixed:
            width, height = 120, 90
        dx, dy = round(width*3/depth), round(height*3/depth)
        yield (640-dx, 360-dy, 640+dx, 360+dy), mixed


def measure(case, hz, policy):
    factor = POLICIES[policy]
    veto = None if factor is None else ScaleVeto(factor, perspective=policy == "perspective")
    tracker = Tracker()
    identity = IdentityGate(["Nova"])
    clean = correct = unsafe = held = 0
    rows = []
    for tick, (box, mixed) in enumerate(frames(case, hz)):
        match, = tracker.step("control", tick, [Detection(box)])
        denied = veto and veto.step(tick, [dict(track=match.track, box=box, blocked=match.obstructed)])
        blocked = match.obstructed or bool(denied)
        # A strong score persists on a composite. Both turn and wide merge
        # intentionally supply identical observations and differ only in truth.
        shown = identity.update("control", tick, [Observation(match.track, {"Nova": .97}, blocked)])
        visible = match.track in shown
        clean += not mixed
        correct += visible and not mixed
        unsafe += visible and mixed
        held += bool(denied)
        rows.append([tick, match.track, mixed, blocked, visible])
    recovery = next(((tick-10*hz)*1000//hz for tick,_,_,_,visible in rows[10*hz:] if visible), None)
    return dict(clean=clean, correct=correct, unsafe_ms=unsafe*1000//hz, held=held,
                unnamed_clean_ms=(clean-correct)*1000//hz, visible_after_10s_ms=recovery, rows=rows)


def report():
    return {hz: {case: {p: measure(case, hz, p) for p in POLICIES} for case in CASES}
            for hz in (1, 5)}


if __name__ == "__main__":
    print(json.dumps(report()))
