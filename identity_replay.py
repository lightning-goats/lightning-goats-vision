"""Measure identity decisions against deterministic synthetic annotations."""

import json

from identity import IdentityGate, Observation


NAMES = ("Cosmo", "Nova", "Newton", "Rowan", "Dexter")
STEP_MS = 200


def scenario_frames():
    pair = {1: "Cosmo", 2: "Nova"}
    five = dict(enumerate(NAMES, start=1))
    return {
        "similar-goats-cross": [(pair, {})] * 5 + [(pair, {1: None, 2: None})] * 2 + [(pair, {})] * 5,
        "turn-away": [(pair, {})] * 5 + [(pair, {2: None})] * 4 + [(pair, {})] * 5,
        "enter-together": [({}, {})] * 3 + [(pair, {})] * 5,
        "return-with-new-track": [(pair, {})] * 5 + [({2: "Nova"}, {})] * 4
        + [({2: "Nova", 3: "Cosmo"}, {})] * 5,
        "five-at-feeder": [(five, {})] * 5 + [(five, {1: "Nova", 3: None, 4: None})] * 4
        + [(five, {})] * 5,
        "confident-wrong-identity": [({1: "Cosmo"}, {})] * 5
        + [({1: "Cosmo"}, {1: "Nova"})] * 5 + [({1: "Cosmo"}, {})] * 5,
    }


def evaluate(frames, *, original=False, timeline=None):
    gate = IdentityGate(NAMES, switch_needed=3, conservative_claims=False) if original else IdentityGate(NAMES)
    metrics = {"track_identity_switches": 0, "wrong_name_ms": 0, "unnamed_track_ms": 0,
               "duplicate_name_frames": 0, "reacquire_ms": [], "wrong_frames": []}
    previous_names = {}
    seen_correct = set()
    lost_at = {}
    for tick, (truth, changes) in enumerate(frames):
        observations = []
        for track, goat in truth.items():
            predicted = changes.get(track, goat)
            scores = predicted if isinstance(predicted,dict) else {predicted:0.97} if predicted else {}
            observations.append(Observation(track, scores,
                                            obstructed=predicted is None))
        shown = gate.update("synthetic", tick, observations)
        metrics["duplicate_name_frames"] += int(len(shown) != len(set(shown.values())))
        for track, goat in truth.items():
            name = shown.get(track)
            if timeline is not None:
                timeline.append([tick*STEP_MS,track,goat,name])
            if name and track in previous_names and previous_names[track] != name:
                metrics["track_identity_switches"] += 1
            if name:
                previous_names[track] = name
            else:
                metrics["unnamed_track_ms"] += STEP_MS
            if name and name != goat:
                metrics["wrong_name_ms"] += STEP_MS
                metrics["wrong_frames"].append({"tick": tick, "track": track, "expected": goat, "shown": name})
        correct = {goat for track, goat in truth.items() if shown.get(track) == goat}
        for goat in seen_correct - correct:
            lost_at.setdefault(goat, tick)
        for goat in sorted(correct & lost_at.keys()):
            metrics["reacquire_ms"].append({"goat": goat, "duration_ms": (tick - lost_at.pop(goat)) * STEP_MS})
        seen_correct.update(correct)
    return metrics


def comparison():
    clean = [({1:"Cosmo"}, {})]
    wrong = [({1:"Cosmo"}, {1:"Nova"})]
    obscured = [({1:"Cosmo"}, {1:None})]
    conflict = [({1:"Cosmo",2:"Nova"}, {1:{"Nova":.96},2:{"Nova":.86}})]
    cases = [
        ("Five wrong updates",scenario_frames()["confident-wrong-identity"]),
        ("Ten wrong updates",clean*5 + wrong*10 + clean*10),
        ("Wrong on arrival",wrong*5 + clean*10),
        ("New occupant on same track",clean*5 + [({1:"Nova"},{})]*10),
        ("Wrong after obstruction",clean*5 + obscured + wrong*5 + clean*10),
        ("Two credible claims",conflict*6 + [({1:"Cosmo",2:"Nova"},{})]*6),
    ]
    results = []
    for title,frames in cases:
        old,new = [],[]
        before = evaluate(frames,original=True,timeline=old)
        after = evaluate(frames,timeline=new)
        rows = []
        for a,b in zip(old,new,strict=True):
            if a[:3]!=b[:3]:
                raise ValueError("Different replay inputs")
            rows.append(a+[b[3]])
        def summary(m):
            return dict(wrong_ms=m["wrong_name_ms"],switches=m["track_identity_switches"],
                        correct=len(rows)-(m["unnamed_track_ms"]+m["wrong_name_ms"])//STEP_MS,
                        duplicates=m["duplicate_name_frames"])
        results.append(dict(title=title,before=summary(before),after=summary(after),rows=rows))
    return results


def report():
    return {"source": "synthetic", "frame_interval_ms": STEP_MS,
            "identity_cases":comparison(),
            "scenarios": {name: evaluate(frames) for name, frames in scenario_frames().items()}}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
