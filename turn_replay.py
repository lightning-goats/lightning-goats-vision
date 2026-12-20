"""Compare fresh identity acquisition after an interruption. All scores are scripted."""
import argparse
from datetime import UTC,datetime
import json
from pathlib import Path
import subprocess

from dashboard import ROOT,Store
from identity import IdentityGate,Observation
from identity_replay import STEP_MS
from motion_audit import compare
from recognition import digest
from reviewed_dataset import save


def replay(sequence,needed,returned):
    gate = IdentityGate(["Dexter","Rowan"],recovery_needed=needed)
    wrong = longest = unnamed = switches = correct = duplicates = 0
    prior = {}
    rows = []
    delay = None
    for tick,(track,call) in enumerate(sequence):
        obs = [] if track is None else [Observation(track,{call:.97} if call else {},obstructed=call is None)]
        shown = gate.update("turn",tick,obs)
        duplicates += int(len(shown)!=len(set(shown.values())))
        name = shown.get(track)
        rows.append([tick*STEP_MS,track if track is not None else "Miss","Dexter",name])
        if name:
            switches += int(track in prior and prior[track]!=name)
            prior[track]=name
        if name=="Dexter":
            correct+=1
            if delay is None and tick>=returned:
                delay=(tick-returned)*STEP_MS
        if not name:
            unnamed+=STEP_MS
        wrong = wrong+STEP_MS if name=="Rowan" else 0
        longest=max(longest,wrong)
    return dict(correct=correct,wrong_ms=sum(r[-1]=="Rowan" for r in rows)*STEP_MS,
                unnamed_ms=unnamed,switches=switches,duplicates=duplicates,longest_ms=longest,
                reacquire_ms=delay),rows


def pair(title,sequence,returned):
    before,left=replay(sequence,3,returned)
    after,right=replay(sequence,6,returned)
    return dict(title=title,before=before,after=after,rows=[a+[b[-1]] for a,b in zip(left,right,strict=True)])


def scenario(mode,burst):
    if mode not in ("turn","miss","replacement"):
        raise ValueError("Unknown interruption")
    track = 2 if mode=="replacement" else 1
    gap = [(1,None)]*4 if mode=="turn" else [(None,None)]
    prefix = [(1,"Dexter")]*5+gap
    tail = [(track,"Rowan")]*burst+[(track,"Dexter")]*(16-burst)
    return pair(f"{mode} · {burst} false updates",prefix+tail,len(prefix))


def platform(trace,anchors):
    observed = compare(trace,anchors)["observed"]["motion"]
    ids = observed["sequence"]
    events = [e for e in observed["events"] if e["missing"] and not e["new_id"]]
    if len(events)!=1 or observed["blocked"] or observed["changes"]:
        raise ValueError("Expected a single clean same-track return")
    first = events[0]["index"]
    # Each sample accounts for one 200 ms observation slot, including the last.
    return [pair(f"Recorded gap · {title}",
                 [(track,"Rowan" if bad and i>=first else "Dexter") for i,track in enumerate(ids)],first)
            for bad,title in ((False,"correct scores"),(True,"wrong scores"))]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace",type=Path)
    parser.add_argument("anchors",type=Path)
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    trace,anchors=[json.loads(path.read_text()) for path in (args.trace,args.anchors)]
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    with store.connect() as db:
        if not db.execute("SELECT 1 FROM dataset_roles WHERE kind='session' AND identifier=? AND split='train'",
                          (anchors["source"],)).fetchone():
            raise ValueError("Training trace required")
    cases = [scenario(m,n) for m in ("turn","miss","replacement") for n in (0,5,6,10,16)]
    cases += platform(trace,anchors)
    report = dict(source=digest([trace,anchors]),identity_cases=cases,step_ms=STEP_MS,
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip())
    for c in cases:
        print(c["title"],[(c[s]["wrong_ms"],c[s]["correct"],c[s]["reacquire_ms"]) for s in ("before","after")])
    key = "turn-"+digest(report)[:18]
    save(store.path.parent/(key+".json"),report|dict(checksum=digest(report)))
    if args.publish:
        record = dict(id=key,title="Recovery after turns and missed detections",status="Scripted scores",
                      revision=report["revision"],timestamp=datetime.now(UTC).isoformat(),
                      recipe="turn_replay.py at 5 Hz. Three versus six fresh votes after an interruption on a continuing track.",
                      input="All names and scores are synthetic. Only the last two cases reuse recorded detection timing and anonymous track IDs.",
                      result="Inspect the cost of delayed recovery and the effect of sustained false predictions.",
                      decision="Experimental only. A different track starts with no warning.",
                      next="Compare with independently labeled continuous footage.",identity_cases=cases)
        with store.connect() as db:
            db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(record)))
        print(key)


if __name__=="__main__":
    main()
