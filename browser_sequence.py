"""Measure first Firefox paint of each recorded decision through the preview socket."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

from browser_reconnect import port,process,request,wait_for,ROOT
from sequence_preview import load


HOOK = """
const canvas=document.querySelector('canvas'),ctx=canvas.getContext('2d');
const text=ctx.fillText, reset=ctx.clearRect, line=ctx.lineTo;
window.samples=[];
let tags=[],tip=null;
ctx.clearRect=function(...args){tags=[];return reset.apply(this,args)};
ctx.lineTo=function(x,y){tip=[x,y];return line.call(this,x,y)};
ctx.fillText=function(label,x,y){
  const out=text.call(this,label,x,y);
  if(label!=='SIMULATION · PRIVATE') tags.push([label,tip]);
  else if(canvas.dataset.sample && window.samples.length<100) {
    const [epoch,seq,stamp]=JSON.parse(canvas.dataset.sample),last=window.samples.at(-1);
    if(!last || last.epoch!==epoch || last.seq!==seq)
      window.samples.push({epoch,seq,stamp,age:Date.now()-stamp,tags});
  }
  return out;
};
"""


def summarize(samples,rows,size):
    width,height=size
    ages=[]
    distances=[]
    seen=set()
    for event in samples:
        i=event["seq"]
        if i in seen or not 0<=i<len(rows):
            raise ValueError("Duplicate or unknown update")
        seen.add(i)
        targets={t["name"]:t["box"] for t in rows[i][1]}
        if Counter(t[0] for t in event["tags"])!=Counter(targets.keys()):
            raise ValueError("Rendered names differ from registered decisions")
        if not 0<=event["age"]<650:
            raise ValueError("Late paint")
        ages.append(event["age"])
        for name,(px,py) in event["tags"]:
            x,y,w,_=targets[name]
            distances.append(math.hypot(px-width*(x+w/2),py-height*y))
    if len(seen)!=len(rows) or not distances:
        raise ValueError(f"Incomplete cycle: {len(seen)} of {len(rows)} updates, {len(distances)} tags")
    def quantiles(values):
        return [round(sorted(values)[math.ceil(len(values)*p)-1],2) for p in (.5,.95)]
    return dict(size=size,updates=len(ages),tags=len(distances),age_ms=quantiles(ages),
                pointer_px=quantiles(distances))


def check(path):
    rows=load(path,ROOT)
    op,dp=port(),port()
    root=f"http://127.0.0.1:{op}"
    driver=f"http://127.0.0.1:{dp}"
    cmd=["geckodriver","--port",str(dp)]
    snap=Path.home()/"snap/firefox/common"
    if snap.is_dir():
        cmd.extend(["--profile-root",str(snap)])
    with process([sys.executable,"overlay.py","--websocket","--training-replay",str(path),"--port",str(op)]),process(cmd):
        wait_for(lambda:request(root+"/geometry"),"No overlay")
        wait_for(lambda:request(driver+"/status"),"No driver")
        caps={"browserName":"firefox","moz:firefoxOptions":{"args":["-headless"]}}
        base=driver+"/session/"+request(driver+"/session","POST",{"capabilities":{"alwaysMatch":caps}})["value"]["sessionId"]
        def js(code):
            return request(base+"/execute/sync","POST",dict(script=code,args=[]))["value"]
        try:
            request(base+"/url","POST",{"url":root+"/"})
            import time
            time.sleep(.4)
            if js("const c=document.querySelector('canvas');return c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(v=>v)"):
                raise RuntimeError("Real page painted replay data")
            for w,h in [(512,288),(1920,1080)]:
                request(base+"/url","POST",{"url":root+"/preview"})
                js(f"document.querySelector('canvas').style.cssText='width:{w}px;height:{h}px';")
                js(HOOK)
                wait_for(lambda:js("return new Set(window.samples.map(s=>s.epoch)).size>=3"),"No complete cycle",20)
                samples=js("return window.samples")
                epoch=list(dict.fromkeys(e["epoch"] for e in samples))[1]
                print(json.dumps(summarize([e for e in samples if e["epoch"]==epoch],rows,[w,h])),flush=True)
        finally:
            request(base,"DELETE")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    check(parser.parse_args().report)
