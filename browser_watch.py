"""Read-only check of the available training replays on the Dell."""
from pathlib import Path
import sys
from browser_reconnect import process,request,port,wait_for


def check(app):
    driver_port=port()
    driver=f"http://127.0.0.1:{driver_port}"
    cmd=["geckodriver","--port",str(driver_port)]
    snap=Path.home()/"snap/firefox/common"
    if snap.is_dir():
        cmd.extend(["--profile-root",str(snap)])
    with process(cmd):

        wait_for(lambda:request(driver+"/status"),"No driver")
        caps={"browserName":"firefox","moz:firefoxOptions":{"args":["-headless"]}}
        base=driver+"/session/"+request(driver+"/session","POST",{"capabilities":{"alwaysMatch":caps}})["value"]["sessionId"]
        def js(script):
            return request(base+"/execute/sync","POST",{"args":[],"script":"const by=id=>document.getElementById(id);"+script})["value"]
        try:
            request(base+"/url","POST",{"url":app+"/watch"})
            wait_for(lambda:js("return !by('play').disabled"),"No playback",30)
            js("""
                const left={name:"Nova",box:[0,100,40,180]};
                const right={name:"Newton",box:[920,100,960,200]};
                const near={name:"Cosmo",box:[30,100,70,180]};
                const tags=(...items)=>placeTags(items,()=>100);
                const both=tags(left,right);
                const history=prepareLayouts({size:[960,540],frames:[
                  {detections:[left,right]},{detections:[]},{detections:[left,left]},
                  {detections:[right]}]});
                if(history.map(f=>f.tags.length).join()!=="2,0,0,1" ||
                   history[3].tags[0].name!==right.name)throw Error("Tag survived missing data");
                const pair=[{name:"A",box:[285,200,315,250]},{name:"B",box:[335,200,365,250]}];
                if(arrange(pair,()=>100,false).length!==1 || tags(...pair).length!==2)
                  throw Error("Compact pair layout");
                if(both.length!==2 || both[0].left!==0 || both[1].left!==840 ||
                   tags(left,near).length!==1 || tags(left,left).length ||
                   tags({name:"Nova",box:[0,20,100,160]}).length ||
                   tags(left,{name:null,box:[50,30,90,80]}).length)
                  throw Error("Crowded tag layout");
            """)
            if "--geometry" in sys.argv:
                from watch_geometry import check as inspect_geometry
                inspect_geometry(js)
            clips=request(app+"/api/clips/playback")
            default=next((i for i,c in enumerate(clips) if any(d["name"] for f in c["frames"]
                         for d in f["detections"])),0)
            if js("return by('recording').selectedIndex")!=default:
                raise RuntimeError("Expected a named recording when available")
            for n,clip in enumerate(clips):
                if js("return by('recording').selectedIndex")!=n:
                    js(f"by('recording').selectedIndex={n};by('recording').dispatchEvent(new Event('change'))")
                    wait_for(lambda:js("return !by('play').disabled"),"Recording change failed",30)
                js("if(by('play').textContent==='Pause')by('play').click()")
                from replay_motion import capture,motion
                draws=capture(js)
                print("Motion",n,motion(clip,draws))
                expected=[]
                for f,draw in zip(clip["frames"],draws,strict=True):
                    names=[d["name"] for d in f["detections"] if d["name"]]
                    expected.append("Predicted · "+", ".join(names) if names else
                                    "Detection without a confident name" if f["detections"] else "No detection")
                    if len(draw["text"])<len(names):
                        expected[-1]+=" · Some tags hidden for clarity"
                named=[i for i,row in enumerate(expected) if row.startswith("Predicted")]
                if js("return by('next-name').disabled") != (not named):
                    raise RuntimeError("Named frame control mismatch")
                if named:
                    sequence=js("""
                        const slider=by('seek'),result=[];
                        slider.value=slider.max;slider.dispatchEvent(new Event('input'));
                        for(let i=0;i<=Number(slider.max);i++){
                          by('next-name').click();result.push(Number(slider.value));
                          if(by('play').textContent!=='Play')throw Error("Expected pause");
                        }
                        return result;
                    """)
                    if sequence!=[named[i%len(named)] for i in range(len(expected))]:
                        raise RuntimeError("Named seek order mismatch")
                for width in (1280,500):
                    request(base+"/window/rect","POST",{"width":width,"height":850})
                    rows=js("""
                        const seek=by('seek'),calls=[];
                        if(document.documentElement.scrollWidth>innerWidth)throw Error('Overflow');
                        for(let i=0;i<=Number(seek.max);i++){
                          seek.value=i;seek.dispatchEvent(new Event('input'));
                          calls.push(by('prediction').textContent);
                        }
                        by('rate').value='0.5';by('play').click();
                        return calls;
                    """)
                    if rows!=expected:
                        raise RuntimeError("Prediction mismatch")
                    wait_for(lambda:js("return by('seek').value!==by('seek').max"),"No loop")
                    js("by('play').click()")
                    print(width,n,len(rows),sum(r.startswith("Predicted") for r in rows))
            for n,clip in enumerate(clips):
                if clip.get("trial")=="left":
                    request(base+"/url","POST",{"url":"about:blank"})
                    request(base+"/url","POST",{"url":app+"/watch#day="+clip["day"]+"&trial=left"})
                    wait_for(lambda:js("return !by('play').disabled"),"Trial unavailable",30)
                    if js("return by('recording').selectedIndex")!=n:
                        raise RuntimeError("Wrong linked trial")
                    print("Linked trial",n)
            js("location.hash='day=missing'")
            wait_for(lambda:js("return by('play').disabled && by('next-name').disabled && !by('prediction').textContent && by('recording').selectedIndex===-1"),"Stale prediction")
            js("location.hash=''")
            wait_for(lambda:js("return !by('play').disabled"),"Recovery failed",30)
            print("Missing link cleared and recovered")
            js("""
                const decode=Image.prototype.decode;
                Image.prototype.decode=function(){
                  Image.prototype.decode=decode;
                  return new Promise((resolve,reject)=>{window.releaseDecode=reject;});
                };
                by('recording').dispatchEvent(new Event('change'));
                location.hash='day=missing';
            """)
            wait_for(lambda:js("return by('recording').selectedIndex===-1"),"Missing link failed")
            js("location.hash=''")
            wait_for(lambda:js("return !by('play').disabled"),"New recording failed",30)
            js("window.releaseDecode(new Error('obsolete frame'))")
            if js("return by('message').textContent.includes('unavailable') || by('play').disabled"):
                raise RuntimeError("Old frame error replaced current recording")
            print("Obsolete decode failure ignored")
        finally:
            request(base,"DELETE")


if __name__=="__main__":
    check(sys.argv[1])
