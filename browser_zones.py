"""Offline Firefox pixel checks for moving, missing and delayed scene exclusions."""

import argparse
import base64
import json
import signal
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from browser_reconnect import ROOT, port, process, request, wait_for


HARNESS = """
window.exercise = function(width, height) {
  canvas.style.width = width + "px";
  canvas.style.height = height + "px";
  clear();
  ordering = undefined;
  const fixed = [.08,.56,.18,.14];
  geometry = {crop:[0,0,1,1],scene:[0,0,1,1],mirror:false,reserved:[fixed],require_dynamic:true};
  let seq = 0;
  const epoch = Date.now();
  const tracks = [{id:"one",name:"Nova",box:[.45,.68,.1,.18]}];
  function packet(reserved, list=tracks) {
    const now = Date.now();
    return {version:1,epoch:"zones",epoch_ms:epoch,seq:++seq,simulated:true,
      frame_ms:now,expires_ms:now+650,tracks:list,reserved};
  }
  function render(data) {
    accept(data);
    renderFrame(performance.now());
  }
  function ink([x,y,w,h]) {
    const left = Math.floor(x*canvas.width), top = Math.floor(y*canvas.height);
    const pixels = ctx.getImageData(left,top,Math.ceil((x+w)*canvas.width)-left,
      Math.ceil((y+h)*canvas.height)-top).data;
    for (let i=3;i<pixels.length;i+=4) if (pixels[i]) return true;
    return false;
  }
  function check(ok, message) {
    if (!ok) throw Error(message + " at " + width + " sequence " + seq);
  }
  const usual = [.35,.61,.30,.075], column = [.3,.15,.4,.65];
  render(packet([]));
  check(ink(usual),"No baseline tag");
  const low = [.32,.61,.36,.1];
  render(packet([low]));
  check(!ink(low) && ink(column),"Tag did not move clear");
  const delayed = packet([]);
  const full = [.26,.12,.5,.7];
  render(packet([full]));
  check(!ink(column),"No safe placement");
  render(delayed);
  check(!ink(column),"Delayed unblocking");
  render(packet([]));
  check(ink(usual),"Release failed");
  for (const invalid of [null,undefined,[[.5,.5,1,1]],Array(17).fill(low)]) {
    const bad = packet(invalid);
    render(bad);
    check(!ink(column),"Invalid reservation retained ink");
    render({...bad,reserved:[]});
    check(!ink(column),"Reused sequence");
    render(packet([]));
    check(ink(usual),"Fresh recovery");
  }
  let visible = 0;
  const displacement = [], horizontal = [], tips = new Map();
  const line = ctx.lineTo, text = ctx.fillText;
  let lastTip;
  ctx.lineTo = function(x,y) { lastTip=[x,y]; line.call(ctx,x,y); };
  ctx.fillText = function(label,x,y) {
    if (palette.has(label)) tips.set(label,lastTip);
    text.call(ctx,label,x,y);
  };
  // Vary only the height of a shallow obstruction so both renderers have clear space above.
  const rises = [];
  for (let step=1;step<=8;step++) {
    const shallow = [.34,.68-step/100,.32,.12];
    tips.clear();
    render(packet([shallow]));
    check(tips.has("Nova") && !ink(shallow),"Shallow obstruction lost a clear placement");
    const rise = .68*height - tips.get("Nova")[1];
    check(Math.abs(rise - (step*height/100 + 2)) < .01,"Unnecessary vertical shift");
    rises.push(+rise.toFixed(2));
  }
  for (let step=0;step<15;step++) {
    const moving = [.70-step*.045,.48,.23,.22];
    const cross = [{id:"a",name:"Nova",box:[.10+step*.047,.68,.1,.1]},
                   {id:"b",name:"Cosmo",box:[.78-step*.047,.68,.1,.1]}];
    tips.clear();
    render(packet([moving],cross));
    for (const animal of cross) {
      const point = tips.get(animal.name);
      if (!point) continue;
      const [x,y] = anchor(animal.box);
      const dx = Math.abs(point[0]-x*width);
      check(y*height-point[1] <= animal.box[3]*height+.001,"Pointer detached vertically");
      horizontal.push(dx);
      displacement.push(Math.hypot(dx,point[1]-y*height));
      check(dx <= Math.min(32,width*.025)+.001,"Pointer detached horizontally");
    }
    check(!ink(moving) && !ink(fixed),"Occupied a reserved pixel");
    if (ink([0,.15,1,.65])) visible++;
  }
  check(visible>=10,"Excess suppression, visible " + visible);
  renderFrame(performance.now()+900);
  check(!ink([0,.15,1,.65]),"Watchdog failure");
  // Failing closed under occlusion must not prevent ordinary movement in a clear area.
  const openCounts = [];
  for (let step=0;step<15;step++) {
    const tracks = [{id:"a",name:"Nova",box:[.25+step*.015,.47,.1,.1]},
                    {id:"b",name:"Cosmo",box:[.8-step*.015,.47,.1,.1]}];
    tips.clear();
    render(packet([],tracks));
    openCounts.push(tips.size);
    check(tips.size===2 && !ink(fixed),"Clear movement lost a tag");
  }
  ctx.lineTo = line;
  ctx.fillText = text;
  displacement.sort((a,b)=>a-b);
  const quantile = q => +displacement[Math.ceil(displacement.length*q)-1].toFixed(2);
  return {width,height,frames:15,visible,violations:0,tags:displacement.length,
    unobstructed_tags:openCounts.reduce((a,b)=>a+b,0),shallow_rise_px:rises, median_px:quantile(.5),p95_px:quantile(.95),max_horizontal_px:+Math.max(...horizontal).toFixed(2)};
};
"""


MOTION = """
window.replayMotion = function(frames,width,height,delay,layout) {
  clear();
  ordering = undefined;
  geometry = layout;
  canvas.style.width = width + "px";
  canvas.style.height = height + "px";
  const originalNow = Date.now, line = ctx.lineTo;
  const epoch = Date.now();
  const errors = [], ages = [];
  let tip, cursor=0, reference=0, count=0, eligible=0;
  try {
    ctx.lineTo = function(x,y) { tip=[x,y]; line.call(ctx,x,y); };
    for (let i=0; ;i++) {
      const stamp = Math.round(i*1000/30);
      if (stamp >= frames[frames.length-1].ms) break;
      Date.now = () => epoch + stamp;
      while (cursor < frames.length && frames[cursor].ms + delay <= stamp) {
        const frame = frames[cursor++];
        accept({version:1, epoch:"recorded-motion", epoch_ms:epoch, seq:cursor, simulated:true,
          frame_ms:epoch+frame.ms, expires_ms:epoch+frame.ms+650, reserved:[],
          tracks:frame.box ? [{name:"Newton", id:String(frame.track), box:frame.box}] : []});
      }
      tip = null;
      // Synthetic wall time drives expiry. Do not let browser execution speed advance the replay.
      renderFrame(0);
      count++;
      if (active?.tracks.length) eligible++;
      if (!tip) continue;
      if (!active?.tracks.length || active.expires_ms<=Date.now()) throw Error("Stale pointer");
      while (reference+1 < frames.length-1 && frames[reference+1].ms<=stamp) reference++;
      const a=frames[reference], b=frames[reference+1];
      const t=(stamp-a.ms)/(b.ms-a.ms);
      const point=anchor(a.target.map((v,j)=>v+t*(b.target[j]-v)));
      if (!point || t<0 || t>1) throw Error("Unaligned reference");
      errors.push(Math.hypot(point[0]*width-tip[0],point[1]*height-tip[1]));
      ages.push(Date.now()-active.frame_ms);
    }
  } finally {
    clear();
    ctx.lineTo=line;
    Date.now=originalNow;
  }
  const stats = data => {
    data.sort((a,b)=>a-b);
    return [.5,.95].map(q=>data.length ? +data[Math.ceil(q*data.length)-1].toFixed(2) : null);
  };
  return {width,height,delay_ms:delay,frames:count,eligible,shown:errors.length,
    age_ms_p50_p95:stats(ages),pointer_px_p50_p95:stats(errors)};
};
"""


def motion_frames(report, anchors):
    """Project only the selected target's geometry and scripted evidence into Firefox."""
    from motion_audit import compare
    from regions import iou
    results = compare(report,anchors)["observed"]["motion"]
    allowed = results["scripted_gate"]["0"]["eligible_at_ms"]

    width,height=report.get("frame_size",(1920,1080))
    def normalize(box):
        x,y,r,b = box
        if not 0 <= x < r <= width or not 0 <= y < b <= height:
            raise ValueError("Invalid recorded detection")
        return [x/width,y/height,(r-x)/width,(b-y)/height]

    output = []
    for frame,target,track in zip(report["frames"],anchors["boxes"],results["sequence"],strict=True):
        ms = round(frame["timestamp"]*1000)
        box = None
        if ms in allowed and track is not None:
            _,index = max((iou(target,p["box"]),i) for i,p in enumerate(frame["items"]))
            box = normalize(frame["items"][index]["box"])
        output.append(dict(ms=ms,track=track,box=box,target=normalize(target)))
    return output


def recorded_trial(base, files, layout):
    from contextlib import closing
    import sqlite3
    from detector_sweep import check_sample
    report,anchors = [json.loads(path.read_text()) for path in files]
    config = json.loads((ROOT/"config.json").read_text())
    with closing(sqlite3.connect((ROOT/config["database"]).as_uri()+"?mode=ro",uri=True)) as db:
        check_sample(db,report["source"],anchors)
    frames = motion_frames(report,anchors)
    geometry = json.loads(layout.read_text())
    for w,h in ((512,288),(1920,1080)):
        for delay in (0,180,400,650):
            result = request(base+"/execute/sync","POST",{"args":[frames,w,h,delay,geometry],
                "script":"return window.replayMotion(...arguments)"})["value"]
            if delay >= 650 and result["shown"]:
                raise RuntimeError("Expired input reached the renderer")
            print(json.dumps(result),flush=True)


def shutdown_trials(base, folder, websocket=False):
    """Measure the first marker-only draw following termination of each isolated demo."""
    path = Path(folder)/"geometry.json"
    geometry = json.loads((ROOT/"overlay_geometry.example.json").read_text())
    path.write_text(json.dumps(geometry | {"require_dynamic":True}))

    def js(code):
        return request(base+"/execute/sync","POST",{"script":code,"args":[]})["value"]

    for index,size in enumerate([(500,506),(1920,1166),(500,506)]):
        request(base+"/window/rect","POST",dict(zip(["width","height"],size)))
        op=port()
        command = [sys.executable,'overlay.py','--demo','--geometry',str(path),'--port',str(op)]
        if websocket:
            command.append("--websocket")
        if index:
            command.append("--demo-scores")
        with process(command) as server:
            root=f"http://127.0.0.1:{op}"
            wait_for(lambda:request(root+"/geometry"),"no overlay")
            request(base+"/url","POST",{"url":root+"/"})
            time.sleep(.3)
            if js("""const c=document.querySelector("canvas");
                  return c.getContext("2d").getImageData(0,0,c.width,c.height).data.some(v=>v!==0);"""):
                raise RuntimeError("Synthetic pixels reached the root")
            request(base+"/url","POST",{"url":root+"/preview"})
            js("""
              const c=document.querySelector('canvas'), ctx=c.getContext('2d');
              const paint=ctx.fillText, reset=ctx.clearRect;
              let seen=false, named=false;
              window.emptyAt=null;
              ctx.clearRect=function(...args){ named=false; return reset.apply(this,args); };
              ctx.fillText=function(...args){
                const result=paint.apply(this,args);
                if(args[0]==='SIMULATION · PRIVATE'){
                  if(seen && !named && !window.emptyAt) window.emptyAt=Date.now();
                  if(named) {window.lastName=Date.now(); seen=true; window.emptyAt=null;}
                } else {
                  named=true;
                  if(args[0].includes(' sats')) window.sawScore=true;
                }
                return result;
              };
            """)
            wait_for(lambda:js('return !!window.lastName && !window.emptyAt'),"no tags")
            if index:
                wait_for(lambda:js("return !!window.sawScore"), "no preview score")
            killed=time.time_ns()//1000000
            server.terminate()
            server.wait(timeout=5)
            wait_for(lambda:js('return !!window.emptyAt'),"no clear",3)
            timing=js("""const c=document.querySelector('canvas'),ctx=c.getContext("2d");
              const data=ctx.getImageData(0,34,c.width,c.height-34).data;
              for(let i=3;i<data.length;i+=4) if(data[i]) throw Error("unexpected ink");
              return [innerWidth,innerHeight,window.lastName,window.emptyAt];""")
            delay=timing[-1]-killed
            print(json.dumps({"viewport":timing[:2],"clear_ms":delay,"scores":bool(index)}),flush=True)
            if not 0 <= delay < 1000:
                raise RuntimeError("Clear outside the one-second target")
            if websocket and index==1:
                # Only the isolated demo child is suspended. The renderer stays connected.
                with process(command) as replacement:
                    wait_for(lambda:request(root+"/geometry"),"No replacement")
                    wait_for(lambda:js("return window.lastName > "+str(killed)+" && !window.emptyAt"),
                             "No recovery after restart",8)
                    frozen=time.time_ns()//1000000
                    replacement.send_signal(signal.SIGSTOP)
                    try:
                        wait_for(lambda:js("return !!window.emptyAt"),"Watchdog failed",3)
                        cleared=js("return window.emptyAt")
                        if not 0<=cleared-frozen<1000:
                            raise RuntimeError("Stalled publisher did not expire in time")
                    finally:
                        replacement.send_signal(signal.SIGCONT)
                    wait_for(lambda:js("return window.lastName > "+str(cleared)+" && !window.emptyAt"),
                             "No fresh labels after resume",6)
                    print(json.dumps(dict(restart=True,stall_clear_ms=cleared-frozen,resume=True)),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Replay visual freeze decisions in the canvas")
    parser.add_argument("--interrupted-report",type=Path,help="Replay a verified private sequence with a freeze")
    parser.add_argument("--feed",action="store_true",help="Measure private feed reset and recovery")
    parser.add_argument("--cuts",action="store_true",help="Measure simulated program cuts over WebSocket")
    parser.add_argument("--websocket", action="store_true", help="Exercise optional socket transport")
    parser.add_argument("--save-examples", action="store_true", help="Save synthetic score canvases under local/")
    parser.add_argument("--motion", nargs=2, type=Path, metavar=("REPORT","ANCHORS"))
    parser.add_argument("--mixed-gaps",action="store_true",help="Compare whole-packet and per-track expiry")
    parser.add_argument("--fast-gaps",action="store_true",help="Replay at double motion speed with shifted outages")
    parser.add_argument("--gaps",action="store_true",help="Measure pointer drift and stale draws through lost packets")
    parser.add_argument("--display-audit",action="store_true",help="Score synthetic tag draws in Firefox")
    parser.add_argument("--geometry", type=Path, default=ROOT/"overlay_geometry.example.json")
    args = parser.parse_args()
    driver_port = port()
    driver = f"http://127.0.0.1:{driver_port}"
    command = ["geckodriver","--port",str(driver_port)]
    snap = Path.home()/"snap/firefox/common"
    if snap.is_dir():
        command.extend(["--profile-root",str(snap)])
    (ROOT/"local").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT/"local") as folder, process(command):
        page = Path(folder)/"zones.html"
        renderer = (ROOT/"overlay_static/overlay.js").read_text()
        page.write_text('<!doctype html><meta charset="utf-8"><canvas></canvas><script>' +
                        renderer + HARNESS + MOTION + (ROOT/"tests/score_replay.js").read_text() +
                        (ROOT/"tests/motion_gaps.js").read_text() + (ROOT/"tests/display_replay.js").read_text() + '</script>')
        wait_for(lambda: request(driver+"/status"), "Firefox unavailable")
        caps = {"browserName":"firefox","moz:firefoxOptions":{"args":["-headless"]}}
        session = request(driver+"/session","POST",{"capabilities":{"alwaysMatch":caps}})
        base = driver+"/session/"+session["value"]["sessionId"]
        try:
            if args.interrupted_report:
                from sequence_interruption import trials
                return trials(base,folder,args.interrupted_report)
            if args.feed:
                from browser_feed import trials
                return trials(base, folder)
            if args.cuts:
                from browser_cuts import trials
                return trials(base, folder)
            request(base+"/url","POST",{"url":page.as_uri()})
            if args.gaps or args.fast_gaps or args.mixed_gaps or args.freeze:
                from display_audit import fixture
                from motion_gaps import measure
                def trial(params):
                    return request(base+"/execute/sync","POST",dict(
                        args=params,script="return window.motionGaps(...arguments)"))["value"]
                if args.freeze:
                    from freeze_replay import display_cases
                    cases = display_cases()
                    for delay in (0,80):
                        for dropped in (0,2):
                            for limit in (650,"guard","strict"):
                                data = trial([cases,1920,1080,delay,dropped,limit,False,0])
                                result = {k:dict(stale=v["absent"],valid=v["drawn"]-v["absent"])
                                          for k,v in data.items()}
                                if any(v["duplicate"] or v["expired"] for v in data.values()):
                                    raise RuntimeError("Invalid simulated name")
                                print(json.dumps(dict(delay=delay,dropped=dropped,limit=limit,**result)),flush=True)
                    return
                if args.mixed_gaps:
                    request(base+"/execute/sync","POST",dict(args=[],script="return window.trackDeadlineCheck()"))
                    for spectator in (False,True):
                        for stride in (1,2):
                            clips=fixture(stride=stride,spectator=spectator)["encounters"]
                            for row in measure(clips,trial,fast=stride==2,compare=True):
                                print(json.dumps(dict(spectator=spectator,**row)),flush=True)
                    return
                clips=fixture(stride=2 if args.fast_gaps else 1)["encounters"]
                for row in measure(clips,trial,fast=args.fast_gaps):
                    print(json.dumps(row),flush=True)
                return
            if args.display_audit:
                from display_audit import evaluate,fixture
                data = fixture()
                for width,height in ((512,288),(1920,1080)):
                    clips = request(base+"/execute/sync","POST",dict(
                        args=[data["encounters"],width,height],
                        script="return window.displayReplay(...arguments)"))["value"]
                    result = evaluate(data | dict(encounters=clips))
                    if not result["overall"]["named"] or result["duplicate_frames"] or result["errors"]:
                        raise RuntimeError("Missing or incorrect synthetic display")
                    print(json.dumps(dict(width=width,height=height,**result)),flush=True)
                return
            if args.motion:
                recorded_trial(base,args.motion,args.geometry)
                return
            for size in ((512,288),(1920,1080)):
                data = request(base+"/execute/sync","POST",{"args":size,
                    "script":"try {return {zones:window.exercise(...arguments), scores:window.scoreReplay(...arguments)}} catch(e) {return {error:String(e)}}"})
                if "error" in data["value"]:
                    raise RuntimeError(data["value"]["error"])
                print(json.dumps(data["value"]),flush=True)
                if args.save_examples:
                    uri = request(base+"/execute/sync","POST",{"args":[],
                        "script":"return document.querySelector('canvas').toDataURL()"})["value"]
                    (ROOT/"local"/f"score-example-{size[0]}.png").write_bytes(
                        base64.b64decode(uri.split(",",1)[1],validate=True))
            shutdown_trials(base, folder, args.websocket)
        finally:
            request(base,"DELETE")


if __name__ == "__main__":
    main()
