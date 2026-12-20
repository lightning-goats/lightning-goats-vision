"""Inject a one-feed freeze into a verified training replay without changing saved decisions."""
from io import BytesIO
import json
from pathlib import Path
import sys
import threading
import time

from feed_continuity import Continuity
from feed_mailbox import FeedMailbox
from identity import IdentityGate, Observation
from recognition import NAMES
from sequence_preview import load

CUT = 7
RESUME = 10


def decisions(frames, start):
    """Rebuild the gate from unaggregated votes after the interruption."""
    gate = IdentityGate(NAMES)
    output = []
    for tick,frame in enumerate(frames[start:],start):
        observations = []
        for d in frame["detections"]:
            vote = d["vote"]
            if ((vote is not None and vote not in NAMES) or type(d["track"]) is not int
                    or type(d["blocked"]) is not bool):
                raise ValueError("Invalid vote trace")
            observations.append(Observation(d["track"],{vote:1.} if vote else {},d["blocked"]))
        output.append(gate.update("recorded",tick,observations))
    return output


def plan(rows,frames=None):
    """Use only registered decisions. Reconfirm each post-break track from scratch."""
    if len(rows)<RESUME+4 or not rows[CUT-1][1]:
        raise ValueError("No visible name before interruption")
    if frames is not None:
        if len(frames)+1 != len(rows):
            raise ValueError("Incomplete evidence")
        for displayed,(_,tags) in zip(decisions(frames,0),rows[:-1],strict=True):
            if displayed!={int(t["id"]):t["name"] for t in tags}:
                raise ValueError("Votes do not reproduce registered names")
        replayed = decisions(frames,RESUME)
    result = list(rows[:CUT])
    gate = IdentityGate(NAMES)
    for i,(ms,tracks) in enumerate(rows[CUT:],CUT):
        if i<RESUME:
            result.append((ms,[]))
            continue
        observations = [Observation(int(t["id"]),{t["name"]:1.}) for t in tracks]
        if frames is not None:
            shown = replayed[i-RESUME] if i<len(frames) else {}
        else:
            shown = gate.update("recovery",i,observations)
        result.append((ms,[t for t in tracks if shown.get(int(t["id"]))==t["name"]]))
    if not any(tags for _,tags in result[RESUME:]):
        raise ValueError("No reconfirmed post-break identity")
    return result


def source(path):
    from PIL import Image
    import clip_review
    from dashboard import ROOT
    from contextlib import closing
    import sqlite3
    from types import SimpleNamespace
    key,rows,frames = load(path,ROOT,with_frames=True)
    dbpath = ROOT/json.loads((ROOT/"config.json").read_text())["database"]
    store = SimpleNamespace(path=dbpath,connect=lambda:closing(
        sqlite3.connect(dbpath.resolve().as_uri()+"?mode=ro",uri=True)))
    pictures = []
    for i in range(len(rows)-1):
        raw = clip_review.frame(store,key,i,image=True)
        with Image.open(BytesIO(raw)) as image:
            pictures.append(image.resize((64,36),Image.Resampling.NEAREST).convert("RGB"))
    return rows,pictures,frames


def play(box,folder,rows,pictures,frames):
    schedule = plan(rows,frames)
    guard = Continuity()
    while not (folder/"go").exists():
        time.sleep(.005)
    epoch = first = box.reset()
    start = time.time_ns()//1000000+100
    deadline = time.monotonic()+.1
    events = []
    for i,(ms,tracks) in enumerate(schedule):
        time.sleep(max(0,deadline+ms/1000-time.monotonic()))
        frozen = CUT<=i<RESUME
        if i<len(pictures):
            reason = guard.observe(pictures[CUT-1 if frozen else i])
            if reason != ("repeat" if frozen else None):
                raise RuntimeError("Unexpected picture change")
        if frozen:
            epoch = box.reset()
            if box.publish(first,start+ms,rows[CUT-1][1],[]):
                raise RuntimeError("Stale result retained")
        elif not box.publish(epoch,start+ms,tracks,[]):
            raise RuntimeError("Missed publication")
        data = json.loads(box.read())
        events.append(dict(epoch=epoch,seq=data["seq"],stamp=data["frame_ms"]))
        if i==CUT:
            time.sleep(.08)
            if box.publish(first,time.time_ns()//1000000,rows[CUT-1][1],[]):
                raise RuntimeError("Late old epoch")
    tmp=folder/"events.tmp"
    tmp.write_text(json.dumps(dict(start=start,events=events)))
    tmp.replace(folder/"events")


def serve():
    import overlay
    folder = Path(sys.argv.pop())
    path = Path(sys.argv.pop())
    rows,pictures,frames = source(path)
    box = FeedMailbox(simulated=True)
    threading.Thread(target=play,args=(box,folder,rows,pictures,frames),daemon=True).start()
    overlay.main(mailbox=box)


def score(paints,events,rows,size,frames=None):
    from browser_sequence import summarize
    expected = plan(rows,frames)
    stamps = events["events"]
    if len(stamps)!=len(expected) or len(paints)!=len(stamps):
        raise ValueError(f"Paint count {len(paints)} expected {len(expected)}")
    mapped = []
    seen = set()
    for i,(paint,event) in enumerate(zip(paints,stamps,strict=True)):
        if CUT<=i<RESUME:
            if event["seq"]!=0 or event["epoch"] in seen:
                raise ValueError("Missing epoch boundary")
        elif (event["stamp"]!=events["start"]+rows[i][0] or
              (i and (event["epoch"]!=stamps[i-1]["epoch"] or event["seq"]!=stamps[i-1]["seq"]+1))):
            raise ValueError("Unscheduled update")
        seen.add(event["epoch"])
        if (paint["epoch"],paint["seq"])!=(event["epoch"],event["seq"]):
            raise ValueError("Unexpected epoch or out-of-order paint")
        if paint["stamp"]!=event["stamp"]:
            raise ValueError("Mismatched frame timestamp")
        mapped.append(paint|dict(seq=i))
    result = summarize(mapped,expected,size)
    recovery = next(i for i in range(RESUME,len(expected)) if expected[i][1])
    draw = lambda i: paints[i]["stamp"]+paints[i]["age"]-events["start"]
    return result|dict(clear_ms=draw(CUT)-rows[CUT][0],
                       recovery_ms=draw(recovery)-rows[RESUME][0],
                       blank_ms=draw(recovery)-draw(CUT))


def trials(base,folder,path):
    from browser_reconnect import ROOT,port,process,request,wait_for
    from browser_sequence import HOOK
    _,rows,frames = load(path,ROOT,with_frames=True)
    def js(code):
        return request(base+"/execute/sync","POST",dict(script=code,args=[]))["value"]
    for w,h in ((512,288),(1920,1080)):
        sub = Path(folder)/str(w)
        sub.mkdir()
        p = port()
        root = f"http://127.0.0.1:{p}"
        args = [sys.executable,"sequence_interruption.py","--demo","--websocket",
                "--port",str(p),str(path.resolve()),str(sub)]
        with process(args):
            wait_for(lambda:request(root+"/geometry"),"No preview",8)
            request(base+"/url","POST",{"url":root+"/preview"})
            js(f"document.querySelector('canvas').style.cssText='width:{w}px;height:{h}px';")
            js(HOOK)
            time.sleep(.4)
            (sub/"go").touch()
            wait_for(lambda:(sub/"events").exists(),"Incomplete publication",10)
            time.sleep(.4)
            paints = js("return window.samples.filter(s=>s.seq!==0 || s.epoch!==window.samples[0].epoch)")
            events = json.loads((sub/"events").read_text())
            print(json.dumps(score(paints,events,rows,[w,h],frames)),flush=True)


if __name__=="__main__":
    serve()
