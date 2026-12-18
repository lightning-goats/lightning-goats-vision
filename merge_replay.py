"""Synthetic single-box collisions, including controls where the track should stay visible."""

import argparse
import json
from collections import namedtuple

from identity import IdentityGate, Observation
from identity_replay import STEP_MS
from tracking import Detection, Tracker
from regions import suppress

Box = namedtuple("Box","box score")


ENTRY = {
    "entry-collapse":"Overlapping arrivals collapse to one detection",
    "entry-suppressed":"Displaced proposal suppressed on entry",
    "entry-duplicate":"Single animal with displaced duplicate",
    "entry-near":"Single animal with near-identical duplicate",
    "entry-weak":"Single animal with weak alternative",
}


def scenario(case, warnings=None):
    if case in ENTRY:
        for tick in range(15):
            if warnings is not None:
                warnings.clear()
            if tick>=10:
                yield [("Nova",(0,0,60,80)),("Cosmo",(80,0,140,80))]
                continue
            if case=="entry-collapse" and tick<3:
                yield [("Nova",(16,0,76,80)),("Cosmo",(64,0,124,80))]
                continue
            raw = [Box((36,0,96,80),.91)]
            if tick<2 and case!="entry-collapse":
                offset = 2 if case=="entry-near" else 8
                raw.append(Box((36+offset,0,96+offset,80),.32 if case=="entry-weak" else .89))
            name = None if case in ("entry-suppressed","entry-collapse") else "Nova"
            yield [(name,p.box) for p in suppress(raw,warnings=warnings)]
        return
    if case in ("suppressed","suppressed-departure"):
        separated = [("Nova",(0,0,60,80)),("Cosmo",(80,0,140,80))]
        close = [("Nova",(16,0,76,80)),("Cosmo",(64,0,124,80))]
        for tick in range(20):
            if tick<3 or tick>=15:
                yield separated
            elif tick<5:
                yield close
            else:
                proposals = [Box((36,0,96,80),.91)]
                if case=="suppressed":
                    proposals.append(Box((44,0,104,80),.89))
                yield [(None if case=="suppressed" else "Nova",p.box) for p in suppress(proposals)]
        return
    if case in ("tight","tight-drop","tight-departure","tight-entry","tight-long"):
        separated = [("Nova",(0,0,60,80)),("Cosmo",(80,0,140,80))]
        close = [("Nova",(30,0,90,80)),("Cosmo",(40,0,100,80))]
        for tick in range(20):
            if tick>=15 or (tick<3 and case not in ("tight-entry","tight-long")):
                yield separated
            elif tick<5:
                yield separated if case=="tight-long" and tick==0 else close
            elif tick==5 and case=="tight-drop":
                yield []
            else:
                yield [("Nova" if case=="tight-departure" else None,(30,0,100,80))]
        return
    pair = [("Nova",(0,0,80,90)), ("Cosmo",(90,0,130,75))]
    group = (0,0,130,90)
    if case == "balanced":
        pair = [("Nova",(0,0,60,90)), ("Cosmo",(70,0,130,90))]
    if case == "single-growth":
        pair = pair[:1]
    for tick in range(15):
        combined = 4 <= tick < 10 or (case == "starts-merged" and tick < 4)
        rows = pair
        if combined:
            shift = (tick-4)*4 if case == "drift" else 0
            box = tuple(n+shift if i%2 == 0 else n for i,n in enumerate(group))
            rows = [(None if case != "single-growth" else "Nova", box)]
            if case == "interruption" and tick in (6,7):
                rows = []
        if (case == "arrival" and tick >= 4) or case == "interruption":
            rows = rows + [("Rowan",(300,0,380,90))]
        if case == "departure":
            rows = pair[:1] if combined else pair
        yield rows


def replay(case, enabled, method="motion"):
    tracker = Tracker(method,guard_merges=enabled)
    gate = IdentityGate(["Nova","Cosmo","Rowan"])
    timeline = []
    warnings = set()
    for tick, rows in enumerate(scenario(case,warnings)):
        matches = tracker.step("simulation",tick,[Detection(box,composite=box in warnings) for _,box in rows])
        # Deliberately simulate a confident classifier on an ambiguous combined crop.
        observations = [Observation(m.track,{name or "Nova":.96},m.obstructed)
                        for (name,_),m in zip(rows,matches)]
        shown = gate.update("simulation",tick,observations)
        for (name,_),m in zip(rows,matches):
            timeline.append([tick*STEP_MS,name,m.track,m.obstructed,shown.get(m.track)])
    ambiguous = [row for row in timeline if row[1] is None]
    clean = [row for row in timeline if row[1] is not None]
    split = 15 if case.startswith(("tight","suppressed")) else 10
    recovery = next((ms-split*STEP_MS for ms in range(split*STEP_MS,(split+5)*STEP_MS,STEP_MS)
                     if all(row[1]==row[4] for row in clean if row[0]==ms)),None)
    return dict(merged_frames=len(ambiguous),
                unsafe_ms=sum(row[4] is not None for row in ambiguous)*STEP_MS,
                clean_correct=sum(row[1]==row[4] for row in clean),clean_total=len(clean),
                wrong_clean_ms=sum(row[4] is not None and row[1]!=row[4] for row in clean)*STEP_MS,
                recovery_ms=recovery, timeline=timeline)


def compare():
    return {case: {mode:replay(case,mode=="guarded") for mode in ("baseline","guarded")}
            for case in ("unequal","balanced","drift","arrival","interruption","departure",
                         "single-growth","starts-merged","tight","tight-drop","tight-departure",
                         "tight-entry","tight-long",*ENTRY,"suppressed","suppressed-departure")}


def timeline(results):
    cases = []
    for case,title in (("unequal","Two unequal animals"), ("starts-merged","Merged on entry"),
                       ("balanced","Equal size"), ("drift","Moving together"),
                       ("arrival","Another animal enters"), ("interruption","Two missed updates"),
                       ("departure","Single departure"), ("single-growth","One expanding box"),
                       ("tight","Tight overlap before merge"),("tight-drop","Miss after tight overlap"),
                       ("tight-departure","One leaves during overlap"),("tight-entry","Enter overlapping"),
                       ("tight-long","Prolonged overlap before merge"),
                       *ENTRY.items(),
                       ("suppressed","One box survives suppression"),
                       ("suppressed-departure","One survivor after departure")):
        prior, current = results[case]["baseline"], results[case]["guarded"]
        rows = []
        for a,b in zip(prior["timeline"],current["timeline"],strict=True):
            if a[:2] != b[:2]:
                raise ValueError("Cannot compare different annotations")
            rows.append([a[0],a[1],a[4],b[4],b[3]])
        cases.append(dict(title=title,before=prior["unsafe_ms"],after=current["unsafe_ms"],
                          correct=current["clean_correct"],oldCorrect=prior["clean_correct"],
                          total=current["clean_total"],rows=rows))
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeline", action="store_true")
    args = parser.parse_args()
    print(json.dumps(timeline(compare()) if args.timeline else compare()))
