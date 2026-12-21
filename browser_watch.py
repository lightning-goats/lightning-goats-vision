"""Read-only check of the platform replay on the Dell."""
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
            js("if(by('play').textContent==='Pause')by('play').click()")
            for width in (1280,500):
                request(base+"/window/rect","POST",{"width":width,"height":850})
                rows=js("""
                    const seek=by('seek'),calls=[],canvas=by('video');
                    if(document.documentElement.scrollWidth>innerWidth)throw Error('Overflow');
                    for(let i=0;i<=Number(seek.max);i++){
                      seek.value=i;seek.dispatchEvent(new Event('input'));
                      if(by('prediction').textContent.includes('Newton'))calls.push(i);
                    }
                    by('rate').value='0.5';by('play').click();
                    return calls;
                """)
                if len(rows)!=11:
                    raise RuntimeError(str(rows))
                wait_for(lambda:js("return by('seek').value!=='17'"),"No loop")
                js("by('play').click()")
                print(width,rows)
        finally:
            request(base,"DELETE")


if __name__=="__main__":
    check(sys.argv[1])
