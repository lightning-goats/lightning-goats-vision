"""Compare additional arrival holds on two fixed private training encounters."""
import json
from pathlib import Path

import motion_audit
import shadow_replay

LOCAL = Path(__file__).resolve().parent/"local"
MARGINS = (0., .10, 1.)


def crossing():
    raw = (LOCAL/"reader-20261218T201342187399Z.json").read_bytes()
    reference = json.loads((LOCAL/"reader-20261218T201342187399Z.foreground.json").read_text())
    days = json.loads((LOCAL/"recording-days.json").read_text())
    shadow_replay.audit(raw,reference,days)
    rows = shadow_replay.verify(json.loads(raw),days)
    for threshold in (.4,.2):
        for margin in MARGINS:
            r = shadow_replay.replay(rows,threshold,arrival_margin=margin)
            scored = shadow_replay.score(r["events"],reference["samples"])
            print("crossing",threshold,margin,r["counts"]["blocked"],scored["counts"])


def platform():
    anchors = json.loads((LOCAL/"platform-anchors.json").read_text())
    for path in sorted(LOCAL.glob("motion-20261215T*.json")):
        report = json.loads(path.read_text())
        source = motion_audit.compare(report,anchors)["observed"]
        for method in motion_audit.METHODS:
            values = []
            for margin in MARGINS:
                r = motion_audit.replay(report["frames"], anchors["boxes"], method,
                                        arrival_margin=margin)
                if r["sequence"] != source[method]["sequence"]:
                    raise ValueError("Changed anonymous association")
                values.append((r["blocked"],r["scripted_gate"]["180"]["visible_ms"]))
            print(path.stem,method,values)


def replacement_opportunities(frames):
    """Count possible warnings with no name evidence to clear the guard."""
    from identity import IdentityGate, Observation
    from tracking import Tracker

    tracker = Tracker(arrival_margin=1.)
    gate = IdentityGate([],arrival_needed=6,replacement_iou=.5)
    contests = replacements = observations = 0
    for tick,boxes in frames:
        matches = tracker.step(0,tick,boxes)
        gate.update(0,tick,[Observation.from_match(m,{},b.box)
                            for m,b in zip(matches,boxes,strict=True)])
        observations += len(matches)
        contests += sum(m.contested for m in matches)
        replacements += sum(m.new_track and not m.contested and m.track in gate.contests
                            for m in matches)
    return observations,contests,replacements


def replacement_check():
    from tracking import Detection

    report = json.loads((LOCAL/"reader-20261218T201342187399Z.json").read_text())
    days = json.loads((LOCAL/"recording-days.json").read_text())
    rows = shadow_replay.verify(report,days)
    for threshold in (.4,.2):
        shadow_replay.replay(rows,threshold,arrival_margin=1.)
        print("crossing",threshold,replacement_opportunities(
            (r["geometry"]["tick"],[Detection(tuple(p["box"]),composite=p["warned"])
                                    for p in r["geometry"]["proposals"] if p["score"]>=threshold])
            for r in rows))
    anchors = json.loads((LOCAL/"platform-anchors.json").read_text())
    for path in sorted(LOCAL.glob("motion-20261215T*.json")):
        report = json.loads(path.read_text())
        motion_audit.compare(report,anchors)
        print(path.stem,replacement_opportunities(
            (i,[Detection(tuple(p["box"]),tuple(p["appearance"])) for p in frame["items"]])
            for i,frame in enumerate(report["frames"])))


def velocity_check():
    """Compare anonymous IDs only on the saved crossing with verified geometry."""
    from tracking import Detection, Tracker

    raw = (LOCAL/"reader-20261218T201342187399Z.json").read_bytes()
    reference = json.loads((LOCAL/"reader-20261218T201342187399Z.foreground.json").read_text())
    days = json.loads((LOCAL/"recording-days.json").read_text())
    shadow_replay.audit(raw,reference,days)
    rows = shadow_replay.verify(json.loads(raw),days)
    for threshold in (.4,.2):
        baseline = shadow_replay.replay(rows,threshold,arrival_margin=1.)["events"]
        tracker = Tracker(arrival_margin=1.,reset_arrival_velocity=True)
        revised = []
        changed = 0
        for row,original in zip(rows,baseline,strict=True):
            geo = row["geometry"]
            boxes = [Detection(tuple(p["box"]),composite=p["warned"])
                     for p in geo["proposals"] if p["score"]>=threshold]
            matches = tracker.step("private",geo["tick"],boxes)
            changed += sum(m.track!=old["track"] for m,old in zip(matches,original["tracks"],strict=True))
            revised.append(dict(frame=row["frame"],tracks=[
                dict(box=list(b.box),track=m.track,blocked=m.obstructed)
                for b,m in zip(boxes,matches,strict=True)]))
        print("changed IDs",threshold,changed)
        for events in (baseline,revised):
            r = shadow_replay.score(events,reference["samples"])
            print(r["counts"],[d["tracks"] for d in r["details"]])


if __name__ == "__main__":
    crossing()
    platform()
    replacement_check()
    velocity_check()
