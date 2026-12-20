"""Read-only Firefox check of the paired motion controls."""
from pathlib import Path
import sys

from browser_reconnect import port,process,request,wait_for


def check(origin,key):
    data=request(origin+"/api/experiments/"+key)["motion_controls"]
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
            setup="""const root=document.getElementById('experiment'),
              strip=document.getElementById('paired-motion'),
              [pick]=root.querySelectorAll("select");"""
            return request(base+"/execute/sync","POST",{"args":list(args),"script":setup+script})["value"]
        try:
            request(base+"/url","POST",{"url":origin+"/#run="+key})
            wait_for(lambda:js("return !!strip"),"Missing report",30)
            for width in (1280,480):
                request(base+"/window/rect","POST",{"width":width,"height":850})
                for name,group in data["targets"].items():
                    result=js("""
                        pick.value=arguments[0];
                        pick.dispatchEvent(new Event("change"));
                        return {rows:[...strip.querySelectorAll("tbody tr")].map(r=>
                            [...r.cells].slice(2).map(c=>c.textContent)),
                            fits:document.documentElement.scrollWidth<=innerWidth}
                    """,name)
                    def cell(pair):
                        return " / ".join({"clear":"Hidden","wrong":"Wrong","correct":"Correct"}[v] for v in pair)
                    calls=group["calls"]
                    expected=[[cell(a),cell(b)] for a,b in zip(calls["global"],calls["local"],strict=True)]
                    if not result["fits"] or result["rows"]!=expected:
                        raise RuntimeError("Layout or paired results changed")
                    print(js("return innerWidth"),name,len(expected),flush=True)
        finally:
            request(base,"DELETE")


if __name__=="__main__":
    check(*sys.argv[1:])
