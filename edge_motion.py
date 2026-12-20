"""Script small departures from the border using archived still geometry and votes."""
from pathlib import Path
import json
import subprocess
from datetime import UTC,datetime

from dashboard import ROOT,Store
from edge_replay import STEP
from exposure_review import checked
from identity import EdgeGate,IdentityGate,Observation
from recognition import NAMES,digest
from tracking import Detection,Tracker


def path(box,offset):
    x,y,r,b=box
    distances=(x,y,1280-r,720-b)
    if min(distances)<0 or min(distances)>2 or offset<0:
        raise ValueError("Expected a border proposal")
    axis=distances.index(min(distances))
    dx,dy=((offset,0),(0,offset),(-offset,0),(0,-offset))[axis]
    moved=(x+dx,y+dy,r+dx,b+dy)
    if not (0<=moved[0]<moved[2]<=1280 and 0<=moved[1]<moved[3]<=720):
        raise ValueError("Outside frame")
    return moved


def simulate(case,mode):
    # Five ticks against the edge, followed by twenty stationary or displaced ticks.
    shifts={"fixed":[0]*20,"jitter":[3,0]*10,"inward":[3]*20,"corrected":[3]*20}
    offsets=[0]*5+shifts[mode]
    tracker=Tracker()
    gates=[IdentityGate(NAMES),EdgeGate(NAMES,(1280,720))]
    tags=[[],[]]
    tracks=set()
    for tick,offset in enumerate(offsets):
        box=path(case["box"],offset)
        m,=tracker.step("border",tick,[Detection(box)])
        tracks.add(m.track)
        vote=case["actual"] if mode=="corrected" and tick>=5 else case["vote"]
        for gate,out in zip(gates,tags,strict=True):
            names=gate.update("border",tick,[Observation.from_match(m,{vote:1.},box)])
            out.append(names.get(m.track))
    if len(tracks)!=1:
        raise ValueError("Unexpected track replacement")
    def metrics(values):
        shown=[n for n in values if n]
        return dict(wrong_ms=STEP*sum(n!=case["actual"] for n in shown),
                    hidden_ms=STEP*values.count(None),switches=sum(a!=b for a,b in zip(shown,shown[1:])),
                    correct_delay=next((STEP*i for i,n in enumerate(values[5:]) if n==case["actual"]),None))
    return list(map(metrics,tags))


def publish(source):
    report=checked(source)
    cases=[c for c in report["results"]["train"]["cases"] if c["ticks"][0]!=c["ticks"][1]]
    results=[]
    for c in cases:
        trials={mode:simulate(c,mode) for mode in ("fixed","jitter","inward","corrected")}
        results.append(dict(actual=c["actual"],vote=c["vote"],trials=trials))
        print(c["actual"],{k:[(x["wrong_ms"],x["hidden_ms"],x["switches"],x["correct_delay"]) for x in v]
                           for k,v in trials.items()})
    key="border-motion-"+digest([report,results])[:18]
    record=dict(id=key,title="What if a border box shifts three pixels?",status="Scripted sensitivity",
                timestamp=datetime.now(UTC).isoformat(),revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                recipe="Start each isolated detection at the border for one second. For four more seconds hold, alternate, or move inward three pixels.",
                input="Use saved geometry and repeat the original vote. In the corrected case supply the reviewed name after moving inward.",
                result="All motion and new votes are simulated at 5 Hz. Delay starts after the first second.",
                decision="A border hold alone cannot correct a persistent false vote once the animal moves inward.",
                next="Collect and review actual entries and exits.",border_motion=results)
    config=json.loads((ROOT/"config.json").read_text())
    with Store(ROOT/config["database"],config).connect() as db:
        db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
    print(key)


if __name__=="__main__":
    import sys
    publish(Path(sys.argv[1]))
