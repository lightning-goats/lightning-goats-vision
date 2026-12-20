"""Exercise the scene guard only in a marked, loopback simulation."""
import json
from pathlib import Path
import sys
import time

from browser_reconnect import port, process, request, wait_for

SERVER = """
import json, sys, threading, time
from pathlib import Path
import overlay, overlay_socket
from program_guard import ProgramGuard, fingerprint
from unittest.mock import patch

marker = Path(sys.argv.pop())
wake = sys.argv.pop() == "wake"
scene = "12345678-1234-1234-1234-123456789abc"
guard = ProgramGuard(fingerprint(scene))
original = overlay_socket.run

class Fake:
    def recv(self, timeout):
        end = time.monotonic()+timeout
        while time.monotonic() < end:
            if marker.exists():
                return '{"op":5,"d":{"eventType":"CurrentProgramSceneChanged"}}'
            time.sleep(.001)
        raise TimeoutError

def serve(args, resource, delay, unused):
    assert args.demo and not args.snapshot_file and not args.program_pin
    epoch = time.time_ns()//1000000
    def sample(path):
        if path != "/preview-snapshot":
            return resource(path)
        status, headers, data = resource(path)
        now = time.time_ns()//1000000
        if not data or not guard.allows(now):
            return 204, {"Content-Length":"0"}, b""
        packet = dict(version=1,simulated=True,epoch="test",epoch_ms=epoch,seq=now-epoch,
                      frame_ms=now,expires_ms=now+650,reserved=[],
                      tracks=[dict(name="Nova",id="one",box=[.45,.68,.1,.18])])
        data = json.dumps(packet).encode()
        return 200, headers | {"Content-Length":str(len(data))}, data
    with patch("obs_stats.read",return_value={"sceneUuid":scene}):
        threading.Thread(target=guard.monitor,args=(Fake(),),daemon=True).start()
        original(args,sample,None,guard.closed if wake else None)

overlay_socket.run = serve
overlay.main()
"""

HOOK = """
const c=document.querySelector('canvas'),ctx=c.getContext('2d');
const text=ctx.fillText, reset=ctx.clearRect;
let named=false;
window.audit={seen:0,blank:0,restored:false,states:[]};
ctx.clearRect=function(...args){named=false;return reset.apply(this,args)};
ctx.fillText=function(label,...args){
  const out=text.call(this,label,...args);
  if(label==="Nova") named=true;
  if(label==="SIMULATION · PRIVATE"){
    const stamp=Date.now();
    if(audit.states.at(-1)?.named!==named) audit.states.push({stamp,named});
    if(named){
      if(audit.blank) audit.restored=true;
      audit.seen=Date.now();
    } else if(audit.seen && !audit.blank) audit.blank=Date.now();
  }
  return out;
};
"""

CHECK = """
const c=document.querySelector("canvas"),ctx=c.getContext("2d");
const pixels=ctx.getImageData(0,0,c.width,c.height).data;
let ink=0,marker=0;
for(let i=3;i<pixels.length;i+=4) if(pixels[i]){
  if(i/4 < 35*c.width) marker++; else ink++;
}
return {...audit,ink,marker,width:c.width,height:c.height};
"""


def trials(base, folder):
    rows = []
    def js(code):
        return request(base+"/execute/sync","POST",{"script":code,"args":[]})["value"]

    for width,height in [(500,506),(1920,1166)]:
        request(base+"/window/rect","POST",dict(width=width,height=height))
        for offset in (0,.035,.07):
            for mode in ("sample","wake"):
                marker = Path(folder)/f"cut-{width}-{offset}-{mode}"
                p = port()
                url = f"http://127.0.0.1:{p}"
                with process([sys.executable,"-c",SERVER,"--demo","--websocket","--port",str(p),
                              mode,str(marker)]):
                    wait_for(lambda:request(url+"/geometry"),"No preview",5)
                    request(base+"/url","POST",{"url":url+"/preview"})
                    js(HOOK)
                    wait_for(lambda:js("return audit.seen"),"Missing Nova tag",5)
                    before = js("""
                        const c=document.querySelector("canvas"),ctx=c.getContext("2d");
                        const ink=(x,y,w,h)=>ctx.getImageData(x,y,w,h).data.some(n=>n);
                        return {marker:ink(7,7,10,10),ink:ink(c.width*.5-50,c.height*.68-60,100,60)};
                    """)
                    if not before["ink"] or not before["marker"]:
                        raise RuntimeError("No tag or simulation marker pixels")
                    seen = js("""
                       if(!audit.states.at(-1)?.named) throw Error("Not visible at arming");
                       audit.blank=0; audit.restored=false; return audit.seen;
                    """)
                    time.sleep(offset)
                    cut = time.time_ns()//1000000
                    marker.touch()
                    wait_for(lambda:js("return audit.blank"),"No marker-only frame",3)
                    time.sleep(.65)
                    after = js(CHECK)
                    elapsed = after["blank"]-cut
                    if (not 0 <= elapsed < 1000 or after["restored"] or after["ink"] or not after["marker"]
                            or cut-seen > 300):
                        raise RuntimeError(f"Invalid clear {after} delta {elapsed}")
                    rows.append(dict(mode=mode,width=after["width"],height=after["height"],
                                     offset_ms=round(offset*1000),clear_ms=elapsed,
                                     prior_blanks=sum(not s["named"] for s in after["states"][1:-1])))
                    print(json.dumps(rows[-1]),flush=True)
    print(json.dumps(summarize(rows)),flush=True)


def summarize(rows):
    """Require complete matched settings. Each cut starts a new guarded session."""
    from statistics import median
    result = []
    if len(rows) != 12:
        raise ValueError("Expected twelve cuts")
    for width, height in ((500,432),(1920,1080)):
        for mode in ("sample","wake"):
            group = [r for r in rows if (r["width"],r["height"],r["mode"]) == (width,height,mode)]
            if sorted(r["offset_ms"] for r in group) != [0,35,70]:
                raise ValueError("Unexpected viewport or offset")
            times = [r["clear_ms"] for r in group]
            if any(type(t) is not int or t < 0 for t in times):
                raise ValueError("Invalid elapsed time")
            result.append(dict(width=width,height=height,mode=mode,minimum=min(times),
                               median=median(times),maximum=max(times)))
    return result
