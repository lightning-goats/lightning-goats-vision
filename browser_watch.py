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
                expected=[]
                for f in clip["frames"]:
                    names=[d["name"] for d in f["detections"] if d["name"]]
                    expected.append("Predicted · "+", ".join(names) if names else
                                    "Detection without a confident name" if f["detections"] else "No detection")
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
        finally:
            request(base,"DELETE")


if __name__=="__main__":
    check(sys.argv[1])
