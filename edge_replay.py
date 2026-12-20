"""Contrast a fixed border hold on registered video and repeated still proposals."""
from collections import defaultdict
from datetime import datetime,UTC
import json
from pathlib import Path
import subprocess
import time

from dashboard import ROOT,Store
from exposure_review import checked
from fit_guard import diagnostic
from identity import IdentityGate,EdgeGate,Observation
from proposal_identity import measure
from recognition import NAMES,digest
from reviewed_dataset import save
from sequence_identity import associate,read_index,validate
from sequence_preview import load
from tracking import Tracker,Detection

TICKS=25
STEP=200


def clip(sequence,trace,store):
    recorded=checked(sequence)
    key,_,frames=load(sequence,ROOT,with_frames=True)
    motion=json.loads(trace.read_text())
    if digest(motion)!=recorded["trace"] or key!=motion["source"]:
        raise ValueError("Unmatched motion trace")
    with store.connect() as db:
        validate(motion,read_index(store,db,key))
    votes=[dict(ridge=[d["vote"],d["reference"],d["margin"]] if d["vote"] else None)
           for f in frames for d in f["detections"]]
    original=associate(motion,votes)
    if original!=frames:
        raise ValueError("Unmatched recorded decisions")
    guarded=associate(motion,votes,edge_px=2)
    return dict(source=digest(recorded),frames=len(frames),identical=original==guarded,
                shown=[[f["ms"] for f in trial if any(d["name"] for d in f["detections"])]
                       for trial in (original,guarded)])


def repeat(rows,proposals):
    if not rows or len({r["session"] for r in rows})!=1:
        raise ValueError("Expected one still")
    sizes={tuple(r["meta"]["frame_size"]) for r in rows}
    if sizes!={(1280,720)} or len(rows)!=len(proposals):
        raise ValueError("Unexpected detector inputs")
    tracker=Tracker()
    gates=[IdentityGate(NAMES),EdgeGate(NAMES,(1280,720))]
    boxes=[tuple(r["meta"]["box"]) for r in rows]
    outputs=[[],[]]
    for tick in range(TICKS):
        matches=tracker.step("still",tick,[Detection(b) for b in boxes])
        votes=[Observation.from_match(m,{n:1.} if n else {},b)
               for m,n,b in zip(matches,proposals,boxes,strict=True)]
        for gate,out in zip(gates,outputs,strict=True):
            shown=gate.update("still",tick,votes)
            if len(set(shown.values()))!=len(shown):
                raise ValueError("Duplicate name")
            out.append([shown.get(m.track) for m in matches])
    return outputs


def compare(rows,calls,split,check):
    if split not in ("train","validation") or len(rows)!=len(calls) or any(r["split"]!=split for r in rows):
        raise ValueError("Mixed replay")
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["session"]].append(i)
    outcomes=[]
    for j,ix in enumerate(groups.values()):
        if j%25==0:
            check()
        group=[rows[i] for i in ix]
        trials=repeat(group,[calls[i] for i in ix])
        for i,r in enumerate(group):
            shown=[[tick for tick,f in enumerate(t) if f[i]] for t in trials]
            if not set(shown[1])<=set(shown[0]):
                raise ValueError("Edge hold released an extra claim")
            outcomes.append(dict(id=r["id"],actual=r["label"],vote=calls[ix[i]],ticks=shown,
                                 box=r["meta"]["box"],context=r["meta"].get("context_box")))
    index={c["id"]:c for c in outcomes}
    summaries=[]
    for arm in range(2):
        calls_by_tick=[measure(rows,[index[r["id"]]["vote"] if t in index[r["id"]]["ticks"][arm]
                                    else None for r in rows]) for t in range(TICKS)]
        summaries.append(dict(last=calls_by_tick[-1],correct=sum(c["correct"] for c in calls_by_tick),
                              wrong=sum(c["wrong"] for c in calls_by_tick)))
    return dict(cases=outcomes,summary=summaries)


def run(archive,validation,sequence,trace,check):
    start=time.monotonic()
    train,val=map(checked,(archive,validation))
    if train["version"]!=val["version"]:
        raise ValueError("Different exports")
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    video=clip(sequence,trace,store)
    with store.connect() as db:
        for r in train["rows"]+val["rows"]:
            label,revision,raw=db.execute("SELECT label,revision,provenance FROM crops WHERE id=?",(r["id"],)).fetchone()
            if (label!=r["label"] or revision!=r["revision"]
                    or json.loads(raw)!=r.get("meta",r.get("provenance"))):
                raise ValueError("Changed review")
    results={}
    for split in ("train","validation"):
        if split=="train":
            rows=train["rows"]
            calls=train["trials"]["agreement"]["raw"]["calls"]
        else:
            from missing_validation import claims
            rows=[r|dict(meta=r["provenance"]) for r in val["rows"]]
            calls=claims(rows,val["results"]["middle"]["predictions"],"agreement")
        result=compare(rows,calls,split,check)
        results[split]=result
        print(split,[(s["last"]["correct"],s["last"]["wrong"],s["correct"],s["wrong"]) for s in result["summary"]])
    check()
    report=dict(source=digest([train,val]),video=video,results=results,step_ms=STEP,ticks=TICKS,
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                timestamp=datetime.now(UTC).isoformat(),elapsed_s=round(time.monotonic()-start,3))
    key=digest(report)
    save(archive.parent/("edge-replay-"+key[:16]+".json"),report|dict(checksum=key))
    print(key[:16],report["elapsed_s"],video["identical"],list(map(len,video["shown"])))


if __name__=="__main__":
    import sys
    with diagnostic(True) as check:
        run(*map(Path,sys.argv[1:]),check)
