"""Read-only Firefox check of a dated request and simulated transitions."""
from pathlib import Path
import sys

from browser_reconnect import port,process,request,wait_for


def check(origin,key):
    data=request(origin+"/api/experiments/"+key)["clip_window"]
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
        def js(script,*args):
            setup="const root=document.getElementById('experiment');"
            return request(base+"/execute/sync","POST",{"args":list(args),"script":setup+script})["value"]
        try:
            request(base+"/url","POST",{"url":origin+"/#run="+key})
            wait_for(lambda:js("return !!root.querySelector('h3')"),"Missing report",30)
            if not js("return root.innerText.includes(arguments[0])",key[16:26]):
                raise RuntimeError("Missing date")
            print("Loaded request",data["phase"],flush=True)
            js("""
              window.testPhase='request';
              window.get=async path=>{
                if (path.startsWith('/api/clips/')) {
                  if (testPhase==='expired-media') throw Error();
                  return {data:{frame:0,hash:'b'.repeat(64)}};
                }
                if (testPhase==='offline') throw Error();
                const iso=m=>new Date(Date.now()+m*60000).toISOString();
                const info={phase:['ready','expired-media'].includes(testPhase)?'ready':'request',
                  start:iso(-30),end:iso(testPhase==='closed'?-5:30),
                  checked:iso(testPhase==='stale'?-15:0),session:'a'.repeat(64),note:'Waiting for GPU headroom.'};
                return {data:{title:'Training clip · example · Waiting',clip_window:info}};
              };
            """)
            for phase,expected in [("request","GPU headroom"),("stale","Status stale"),
                                   ("closed","Window ended"),("ready","Review this training clip"),
                                   ("expired-media","Review unavailable"),("offline","Retrying"),
                                   ("request","GPU headroom")]:
                js("window.testPhase=arguments[0];showExperiment(true)",phase)
                wait_for(lambda:js("return root.innerText.includes(arguments[0])",expected),expected)
                link=js("return root.querySelector('a')?.getAttribute('href')||null")
                target="/clips#clip="+"a"*64+"&frame=0&hash="+"b"*64 if phase=="ready" else None
                if link!=target:
                    raise RuntimeError("Unexpected review destination")
                print("Simulated",phase,flush=True)
        finally:
            request(base,"DELETE")


if __name__=="__main__":
    check(*sys.argv[1:])
