"""Stress repeated identity errors after a scripted disappearance in reviewed stills."""
from collections import Counter
from datetime import UTC,datetime
import json
from pathlib import Path
import subprocess
import time

from absent_scene import inputs
from exposure_review import checked
from fit_guard import diagnostic
from identity import IdentityGate,Observation
from recognition import NAMES,digest
from regions import iou
from reviewed_dataset import save
from tracking import Detection,Tracker,overlapping
from visibility_audit import flags

RULES=("baseline","edge","recent","both","fresh")
SETTINGS=dict(edge_px=2,history_ticks=5,minimum_iou=.50,hz=5,warm=3,missing=8,return_ticks=4)


def near_edge(meta):
    x,y,r,b=meta["box"]
    w,h=meta["frame_size"]
    return min(x,y,w-r,h-b)<=SETTINGS["edge_px"]


class RecentOverlap:
    """Carry only the geometry of recent overlaps. Never carry a name."""
    def __init__(self):
        self.history=[]

    def update(self,boxes):
        blocked=overlapping(boxes)
        recent={i for i,b in enumerate(boxes)
                if any(iou(b,old)>=SETTINGS["minimum_iou"] for group in self.history for old in group)}
        self.history.append([boxes[i] for i in blocked])
        self.history=self.history[-SETTINGS["history_ticks"]:]
        return recent


def simulate(group,index,method,*,missing_ticks=None):
    if missing_ticks is None:
        missing_ticks=SETTINGS["missing"]
    if type(missing_ticks)!=int or not 1<=missing_ticks<=25:
        raise ValueError("Invalid duration")
    if (not 2<=len(group)<=5 or any(r["split"]!="train" for r in group)
            or len({(r["session"],r["captured_utc"]) for r in group})!=1
            or group[index]["label"] not in NAMES):
        raise ValueError("Invalid training loss")
    tracker=Tracker("motion")
    gate=IdentityGate(NAMES)
    fresh_gate=IdentityGate(NAMES)
    risk=RecentOverlap()
    missing=group[index]["label"]
    rest=group[:index]+group[index+1:]
    states=[]
    for phase,items,count in (("before",group,SETTINGS["warm"]),("lost",rest,missing_ticks),
                              ("return",group,SETTINGS["return_ticks"])):
        boxes=[tuple(r["meta"]["box"]) for r in items]
        marks=flags([r["meta"] for r in items])
        calls=[None if m & {"covered","shape"} else r["calls"][method] for m,r in zip(marks,items)]
        observations=[Detection(b) for b in boxes]
        for _ in range(count):
            tick=len(states)
            matches=tracker.step("still",tick,observations)
            votes=[Observation.from_match(m,{n:1.} if n else {},b)
                   for m,n,b in zip(matches,calls,boxes,strict=True)]
            names=gate.update("still",tick,votes)
            recent=risk.update(boxes)
            # Keep the conflict veto during a hold. Discard votes after conflict
            # resolution so held observations cannot contribute to reacquisition.
            fresh=fresh_gate.update("still",tick,votes)
            for i,m in enumerate(matches):
                if i in recent or near_edge(items[i]["meta"]):
                    fresh.pop(m.track,None)
                    fresh_gate.tracks.pop(m.track,None)
            if any(names.get(k)!=v for k,v in fresh.items()):
                raise ValueError("Fresh gate introduced a new claim")
            if len(set(names.values()))!=len(names):
                raise ValueError("Duplicate names")
            states.append([(r,names.get(m.track),near_edge(r["meta"]),j in recent,fresh.get(m.track))
                           for j,(r,m) in enumerate(zip(items,matches,strict=True))])
    start=SETTINGS["warm"]
    end=start+missing_ticks
    metrics={}
    for rule in RULES:
        totals=Counter()
        transfers=[]
        for tick,frame in enumerate(states):
            for r,name,edge,recent,cleared in frame:
                if rule=="fresh":
                    name=cleared
                if not name or edge and rule in ("edge","both") or recent and rule in ("recent","both"):
                    continue
                if start<=tick<end:
                    totals["correct" if name==r["label"] else "wrong"]+=1
                    if name==missing:
                        transfers.append(dict(tick=tick-start,id=r["id"],actual=r["label"]))
                elif tick==end-1+SETTINGS["return_ticks"]:
                    totals["return_correct" if name==r["label"] else "return_wrong"]+=1
        totals.update(transfers=len(transfers),affected=int(bool(transfers)),
                      early=int(any(t["tick"]<5 for t in transfers)))
        metrics[rule]=dict(counts=totals,transfers=transfers)
    return dict(id=group[index]["id"],name=missing,metrics=metrics)


def run(source,prior_path,method,check):
    if method not in ("ridge","agreement"):
        raise ValueError("Unexpected recognition method")
    start=time.monotonic()
    base,rows,store,scenes,groups,raw,verify=inputs(source,check)
    prior=checked(prior_path)
    if prior["source"]!=digest(base) or prior["models"]!=raw["models"]:
        raise ValueError("Different cross-day fits")
    trials=[]
    for group in groups.values():
        if len(group)<2:
            continue
        for i,r in enumerate(group):
            if r["label"] in NAMES:
                if len(trials)%40==0:
                    check()
                trials.append(simulate(group,i,method))
    if len(trials)!=sum(v["removed"] for v in prior["results"][method]["by_name"].values()):
        raise ValueError("Changed removal sample")
    totals={rule:sum((t["metrics"][rule]["counts"] for t in trials),Counter()) for rule in RULES}
    verify()
    record=dict(source=digest(prior),method=method,settings=SETTINGS,trials=trials,totals=totals,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3))
    key=digest(record)
    save(source.parent/("loss-timing-"+key[:16]+".json"),record|dict(checksum=key))
    print(method,key[:16],record["elapsed_s"],totals)


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],check)
