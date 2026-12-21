"""One dated Dell training request with at most one capture and one preparation."""
from datetime import UTC,date,datetime,time
import json
import os
import sqlite3
import subprocess
from contextlib import closing

from clip_preflight import inspect
from clip_store import ZONE,PATTERN,calendar,available
from crop_queue import DEFAULT_RESERVE
from dashboard import ROOT,Store
from fit_guard import diagnostic
from prepare_clip import prepare
from shadow_runtime import pause_optional
from training_clip import admit,collect
from vision_control import state


def folder(root,day):
    if date.fromisoformat(day).isoformat()!=day:
        raise ValueError("Use ISO date")
    path=root/("clip-request-"+day)
    if path.is_symlink():
        raise ValueError("Unsafe request")
    return path


def record(path,data):
    # Exclusive creation before an external action. Even a partial file consumes
    # the attempt after a crash. No additional camera connection on restart.
    with path.open("x") as out:
        json.dump(data,out)
        out.flush()
        os.fsync(out.fileno())
    fd=os.open(path.parent,os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def opening(hour):
    if type(hour) is not int or not 8<=hour<17:
        raise ValueError("Expected a Denver start hour from 8 through 16")
    return time(hour)


def arm(root,day,now,*,start_hour=8):
    target=folder(root,day)
    planned=datetime.combine(date.fromisoformat(day),opening(start_hour),tzinfo=ZONE)
    control=state()
    if (now.tzinfo is None or now>=planned or control["mode"]!="collection"
            or calendar(root,planned)[1]!=day):
        raise ValueError("Expected a future training window with collection enabled")
    target.mkdir(mode=0o700)
    record(target/"request",dict(day=day,control=control,start_hour=start_hour))
    return "armed"


def phase(path):
    for name in ("expired","ready","preparing","captured","attempted","request"):
        if (path/name).exists() or (path/name).is_symlink():
            return name
    return "absent"


def recent(root,now):
    try:
        data=json.loads((root/"instar-status.json").read_text())
        stamp=datetime.fromisoformat(data["received_utc"])
        return (data["state"]=="received" and data["channel"]==13
                and (data["width"],data["height"])==(1280,720)
                and 0<=(now-stamp).total_seconds()<600)
    except (OSError,TypeError,ValueError,KeyError):
        return False


def allowed(root,path,day,now):
    local=now.astimezone(ZONE)
    if local.date().isoformat()!=day or not 8<=local.hour<17:
        return False
    request=json.loads((path/"request").read_text())
    return (local.time()>=opening(request.get("start_hour",8)) and request["day"]==day and request["control"]["mode"]=="collection"
            and request["control"]==state() and calendar(root,now)[1]==day and not pause_optional())


def safe_note(outcome):
    messages={
        "outside window or disabled":"Outside the scheduled hours or collection paused or disabled.",
        "waiting for camera receipt":"Waiting for a recent camera snapshot.",
        "stale receipt":"The camera receipt expired during admission.",
        "request changed":"Request or collection controls changed.",
    }
    if outcome in messages:
        return messages[outcome]
    reasons={"training_date":"training date","clip_storage":"recording space",
             "collection":"collection permission","reader":"video reader",
             "local_camera_settings":"camera settings","workers_idle":"busy workers",
             "timer_gap":"time before next worker","broadcast":"stream health",
             "cpu_sample":"CPU temperature or telemetry","GPU":"GPU headroom"}
    if outcome.startswith("waiting for "):
        keys=outcome.removeprefix("waiting for ").split(", ")
        if all(k in reasons for k in keys):
            return "Waiting for "+", ".join(reasons[k] for k in keys)+"."
    return "Check interrupted. Consult the Dell service journal."


def report(database,day,outcome=None,*,now=None):
    path=folder(database.parent,day)
    step=phase(path)
    if step=="absent":
        return
    start=opening(json.loads((path/"request").read_text()).get("start_hour",8))
    info={
        "request":("Waiting",f"One camera attempt permitted from {start:%H:%M} to 16:59 Denver time on the assigned day.","Wait for all admission checks. This request cannot run on another date."),
        "expired":("Window closed","The window ended before all stages completed.","Check earlier receipts and the local service journal."),
        "attempted":("Stopped","The camera attempt was reserved without a completed receipt.","Inspect the local service journal before any manual action."),
        "captured":("Recorded","A private video-only training clip was saved.","Wait for the separate CUDA review window."),
        "preparing":("Stopped","Review preparation started without a completion receipt.","Inspect the review index and service journal."),
        "ready":("Ready","Review frames indexed. Original recording remains private.","Review the encounter in Training clips."),
    }
    status,result,action=info[step]
    prefix="training-window-"+day+"-"
    key=prefix+("armed" if step=="request" else step)
    now=now or datetime.now(UTC)
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,timeout=2).strip()
    item=dict(id=key,title="Training clip · "+day+" · "+status,status=status,
              timestamp=now.isoformat(),revision=revision,
              recipe="One dated request. Check recent camera receipt, streaming health, collection controls and storage.",
              input="Six-second capture window on an assigned training date. Video only.",
              result=result,decision="No automatic retries after a camera or preparation attempt.",next=action)
    window=dict(phase=step,checked=now.isoformat() if outcome is not None else None,
                start=datetime.combine(date.fromisoformat(day),start,tzinfo=ZONE).isoformat(),
                end=datetime.combine(date.fromisoformat(day),time(17),tzinfo=ZONE).isoformat())
    if outcome is not None and step in ("request","captured") and outcome!=step:
        window["note"]=safe_note(outcome)
    if step=="ready":
        receipt=json.loads((path/"captured").read_text())
        match=PATTERN.fullmatch(receipt["clip"])
        if match and receipt["day"]==day:
            window["session"]=match[2]
    current=prefix+"request"
    with closing(sqlite3.connect(database.resolve().as_uri()+"?mode=rw",uri=True,timeout=1)) as db:
        with db:
            old=db.execute("SELECT report FROM experiments WHERE id=?",(current,)).fetchone()
            if old:
                previous=json.loads(old[0])
                if "clip_window" not in previous:
                    # Preserve the original single-event request during upgrade.
                    archived=dict(previous,id=prefix+"armed")
                    db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",
                               (archived["id"],json.dumps(archived)))
                elif outcome is None and previous["clip_window"]["phase"]==step and previous["clip_window"]["start"]==window["start"]:
                    return
            db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",(key,json.dumps(item)))
            live=dict(item,id=current,clip_window=window)
            db.execute("INSERT OR REPLACE INTO experiments VALUES (?,?)",(current,json.dumps(live)))


def run_tick(base,day,clock):
    database=base/json.loads((base/"config.json").read_text())["database"]
    before=phase(folder(database.parent,day))
    outcome=None
    try:
        outcome=tick(base,day,clock)
        return outcome
    finally:
        if before in ("request","captured"):
            report(database,day,outcome or "interrupted",now=clock())
        elif before!="absent":
            report(database,day)


def tick(base,day,clock):
    config=json.loads((base/"config.json").read_text())
    database=base/config["database"]
    root=database.parent
    path=folder(root,day)
    step=phase(path)
    if step not in ("request","captured"):
        return step
    now=clock()
    if now>=datetime.combine(date.fromisoformat(day),time(17),tzinfo=ZONE):
        record(path/"expired",dict(utc=now.isoformat(),previous=step))
        return "expired"
    if not allowed(root,path,day,now):
        return "outside window or disabled"
    if step=="request" and not recent(root,now):
        return "waiting for camera receipt"
    info=inspect(base,now)
    holds=set(info["capture_holds"])
    if step=="captured":
        holds-=set(("clip_storage","local_camera_settings"))
        if not info["gpu_headroom"]:
            holds.add("GPU")
    if holds:
        return "waiting for "+", ".join(sorted(holds))
    reserve=config.get("reserve_bytes",DEFAULT_RESERVE)
    with diagnostic(True) as check:
        if phase(path)!=step or not allowed(root,path,day,clock()):
            return "request changed"
        store=Store(database,config)
        if step=="request":
            admit(store,clock(),reserve)
            if not recent(root,clock()):
                return "stale receipt"
            def claim():
                instant=clock()
                if not allowed(root,path,day,instant) or not recent(root,instant):
                    raise ValueError("Changed admission")
                record(path/"attempted",dict(utc=instant.isoformat()))
            result=collect(store,reserve,check,before_open=claim)
            record(path/"captured",result)
            return "captured"
        result=json.loads((path/"captured").read_text())
        match=PATTERN.fullmatch(result["clip"])
        if not match or result["day"]!=day:
            raise ValueError("Invalid source")
        stamp=datetime.strptime(match[1],"%Y%m%dT%H%M%S%fZ").replace(tzinfo=UTC)
        if calendar(root,stamp)[1]!=day:
            raise ValueError("Wrong training day")
        source=available(root,reserve,clock().timestamp())/result["clip"]
        check()
        record(path/"preparing",dict(utc=clock().isoformat()))
        prepare(store,source,check)
        record(path/"ready",dict(utc=clock().isoformat()))
        return "ready"


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("arm","tick","status"))
    parser.add_argument("day")
    parser.add_argument("--start-hour",type=int,choices=range(8,17))
    args=parser.parse_args()
    if args.start_hour is not None and args.action!="arm":
        parser.error("--start-hour is only valid with arm")
    try:
        database=ROOT/json.loads((ROOT/"config.json").read_text())["database"]
        root=database.parent
        if args.action=="arm":
            print(arm(root,args.day,datetime.now(UTC),start_hour=args.start_hour or 8))
            report(database,args.day)
        elif args.action=="status":
            print(phase(folder(root,args.day)))
        else:
            print(run_tick(ROOT,args.day,lambda:datetime.now(UTC)))
    except Exception as error:
        raise SystemExit("Clip request stopped ("+type(error).__name__+")") from None
