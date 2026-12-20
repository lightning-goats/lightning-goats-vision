"""Score displayed names against fixed-cadence, independently annotated video samples."""

import argparse
from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path

from recognition import NAMES, digest
from regions import iou
from tracking import assignment, MAX_ANIMALS

STEP = 200
OVERLAP = .50


def assign(animals, tags):
    """Maximize match count then total IoU, without using either set of names."""
    for group in (animals,tags):
        if len(group)>MAX_ANIMALS:
            raise ValueError("Too many annotations or displayed tags")
        for row in group:
            x,y,r,b = row["box"]
            if (not all(type(n) in (int,float) for n in row["box"]) or
                    not 0<=x<r<=1 or not 0<=y<b<=1):
                raise ValueError("Expected normalized corner coordinates")
    # Losing one match costs more than every possible IoU improvement combined.
    missing = MAX_ANIMALS+1
    costs = [[1-v if (v:=iou(a["box"],t["box"]))>=OVERLAP else missing
              for t in tags] for a in animals]
    result = assignment(costs,missing)
    total = sum(costs[i][j] if j is not None else missing for i,j in enumerate(result))
    # Equally optimal associations are ambiguous. Never resolve a tie using the labels.
    for i,j in enumerate(result):
        if j is None:
            continue
        original = costs[i][j]
        costs[i][j] = missing
        other = assignment(costs,missing)
        alternate = sum(costs[k][v] if v is not None else missing for k,v in enumerate(other))
        costs[i][j] = original
        if alternate<=total+1e-9:
            raise ValueError("Ambiguous spatial assignment requires independent review")
    return result


def ratio(a,b):
    return a/b if b else None


def summarize(groups):
    counts = Counter()
    days = defaultdict(Counter)
    for day,values in groups:
        counts.update(values)
        days[day].update(values)
    result = {k:counts[k] for k in ("visible","identifiable","named","correct","useful",
                                   "unmatched_tags","switches","unnamed")}
    result["encounters"] = len(groups)
    result["days"] = len(days)
    result["withheld"] = {reason:counts[reason] for reason in
                          ("association","acquisition","reconfirmation","layout","unspecified")}
    result["switches_per_goat_hour"] = ratio(3600000*counts["switches"],STEP*counts["visible"])
    for metric,num,den in (("precision","correct","named"),("coverage","useful","identifiable"),
                           ("all_visible_coverage","correct","visible")):
        result[metric] = ratio(counts[num],counts[den])
        # Sensitivity to whole days, never treat neighboring frames as independent trials.
        values = [ratio(counts[num]-d[num],counts[den]-d[den]) for d in days.values()]
        result[metric+"_omit_day_range"] = ([min(values),max(values)]
            if len(values)>1 and None not in values else None)
    return result


def evaluate(data):
    if data["step_ms"]!=STEP or data["scope"] not in ("synthetic","training","validation","holdout"):
        raise ValueError("Expected fixed 5 Hz evaluation and explicit scope")
    grouped = defaultdict(list)
    errors,duplicates,crossings,recoveries = [],[],[],[]
    sessions = {}
    seen = set()
    frames = 0
    for clip in data["encounters"]:
        session,day,key = clip["session"],clip["day"],clip["encounter"]
        date.fromisoformat(day)
        if (not session or not key or key in seen or sessions.setdefault(session,day)!=day
                or not clip["frames"]):
            raise ValueError("Duplicate encounter, missing samples or inconsistent recording day")
        seen.add(key)
        counts = defaultdict(Counter)
        previous,wrong,lost = {},{},{}
        visible_correct = set()
        crossing = None
        for index,frame in enumerate(clip["frames"]):
            stamp = frame["ms"]
            if type(stamp) is not int or stamp!=index*STEP:
                raise ValueError("Missing or out-of-order sample")
            frames += 1
            animals,tags = frame["animals"],frame["tags"]
            marked = [a["name"] for a in animals if a["name"] is not None]
            if len(set(marked))!=len(marked) or not set(marked)<=set(NAMES):
                raise ValueError("Invalid ground truth")
            names = Counter(t["name"] for t in tags)
            if not set(names)<=set(NAMES):
                raise ValueError("Invalid displayed name")
            repeated = sorted(n for n,k in names.items() if k>1)
            if repeated:
                duplicates.append(dict(encounter=key,ms=stamp,names=repeated))
            matched = assign(animals,tags)
            by_tag = {j:i for i,j in enumerate(matched) if j is not None}
            correct = set()
            failures = set()
            for i,a in enumerate(animals):
                name = a["name"]
                if type(a["identifiable"]) is not bool or (not name and a["identifiable"]):
                    raise ValueError("Invalid visibility annotation")
                label = tags[matched[i]]["name"] if matched[i] is not None else None
                c = counts[name or "unknown"]
                c["visible"] += 1
                c["identifiable"] += int(a["identifiable"])
                c["unnamed"] += int(label is None)
                if label is None:
                    reason = a.get("withheld","unspecified")
                    if reason not in ("association","acquisition","reconfirmation","layout","unspecified"):
                        raise ValueError("Invalid reason for withholding a tag")
                    c[reason] += 1
                if name and label:
                    c["switches"] += int(name in previous and previous[name]!=label)
                    previous[name] = label
                    if name==label:
                        correct.add(name)
                        c["correct"] += 1
                        c["useful"] += int(a["identifiable"])
            for j,tag in enumerate(tags):
                label = tag["name"]
                counts[label]["named"] += 1
                target = animals[by_tag[j]]["name"] if j in by_tag else "spurious"
                counts[label]["unmatched_tags"] += int(j not in by_tag)
                if label!=target:
                    failures.add((label,target or "unknown"))
            for failure in sorted(failures):
                if failure not in wrong:
                    event = dict(encounter=key,start_ms=stamp,shown=failure[0],expected=failure[1],duration_ms=0)
                    wrong[failure] = event
                    errors.append(event)
                wrong[failure]["duration_ms"] += STEP
            wrong = {k:v for k,v in wrong.items() if k in failures}
            for name in sorted(visible_correct-correct):
                lost[name] = dict(encounter=key,name=name,start_ms=stamp,delay_ms=None)
                recoveries.append(lost[name])
            for name in correct & lost.keys():
                event = lost.pop(name)
                event["delay_ms"] = stamp-event["start_ms"]
            visible_correct = correct
            if type(frame["crossing"]) is not bool:
                raise ValueError("Annotate every crossing")
            if frame["crossing"]:
                if crossing is None:
                    crossing = dict(encounter=key,start_ms=stamp,duration_ms=0,wrong_frames=0,
                                    visible=0,correct=0,duplicate_frames=0)
                    crossings.append(crossing)
                crossing["duration_ms"] += STEP
                crossing["wrong_frames"] += int(bool(failures))
                crossing["duplicate_frames"] += int(bool(repeated))
                crossing["visible"] += len(animals)
                crossing["correct"] += len(correct)
            else:
                crossing = None
        total = Counter()
        for name,c in counts.items():
            grouped[name].append((day,c))
            total.update(c)
        grouped["overall"].append((day,total))
    if not frames:
        raise ValueError("No sampled frames")
    return dict(scope=data["scope"],version=digest(data),step_ms=STEP,iou=OVERLAP,frames=frames,
                sessions=len(sessions),overall=summarize(grouped["overall"]),
                goats={n:summarize(grouped[n]) for n in NAMES},
                unknown_visible=sum(c["visible"] for _,c in grouped["unknown"]),
                errors=errors,longest_error_ms=max((e["duration_ms"] for e in errors),default=0),
                duplicate_frames=duplicates,crossings=crossings,recoveries=recoveries)


def fixture(*,stride=1,spectator=False):
    """Drive the real anonymous tracker and identity gate with scripted scores."""
    from tracking_replay import scenarios
    from tracking import Tracker,Detection
    from identity import IdentityGate,Observation
    clips = []
    for key,sequence in scenarios().items():
        tracker,gate = Tracker(),IdentityGate(NAMES)
        frames = []
        named = set()
        for tick,(epoch,points) in enumerate(sequence[::stride]):
            if spectator and key!="crowd":
                points=[*points,(NAMES[2],Detection((350,307,426,373),(.9,)))]
            matches = tracker.step(epoch,tick,[item for _,item in points])
            shown = gate.update(epoch,tick,[Observation(m.track,{name:.96},m.obstructed)
                                for m,(name,_) in zip(matches,points)])
            frame = dict(ms=tick*STEP,animals=[],tags=[],epoch=epoch,
                         crossing=key in ("cross","turn-back","crowd") and 7<=tick*stride<=12)
            for (name,item),m in zip(points,matches):
                box = [v/d for v,d in zip(item.box,(800,450,800,450))]
                frame["animals"].append(dict(name=name,box=box,identifiable=True))
                if m.track in shown:
                    frame["tags"].append(dict(name=shown[m.track],box=box,id=str(m.track)))
                    named.add(name)
                else:
                    frame["animals"][-1]["withheld"] = ("association" if m.obstructed else
                        "reconfirmation" if name in named else "acquisition")
            frames.append(frame)
        clips.append(dict(session=key,day="2000-01-01",encounter=key,frames=frames))
    return dict(scope="synthetic",step_ms=STEP,encounters=clips)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path,nargs="?",help="Annotated JSON with observed tags")
    args = parser.parse_args()
    data = json.loads(args.path.read_text()) if args.path else fixture()
    print(json.dumps(evaluate(data),indent=2))


if __name__=="__main__":
    main()
