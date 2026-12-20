"""Read-only Firefox check of private interruption timelines."""
from pathlib import Path
import sys

from browser_reconnect import port,process,request,wait_for


def check(origin,key):
    data=request(origin+"/api/experiments/"+key)["worker_recovery"]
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
              strip=document.getElementById('recovery-comparison'),
              [pick]=root.querySelectorAll("select");"""
            return request(base+"/execute/sync","POST",{"args":list(args),"script":setup+script})["value"]
        try:
            request(base+"/url","POST",{"url":origin+"/#run="+key})
            wait_for(lambda:js("return !!strip"),"Missing report",30)
            for width in (1280,480):
                request(base+"/window/rect","POST",{"width":width,"height":850})
                for mode in sorted({g["mode"] for g in data["groups"]}):
                    groups=[g for g in data["groups"] if g["mode"]==mode]
                    result=js("""
                        pick.value=arguments[0];
                        pick.dispatchEvent(new Event("change"));
                        return {count:strip.querySelectorAll("tbody tr").length,
                            columns:strip.querySelectorAll("th").length,
                            stale:[...strip.querySelectorAll("td")].filter(c=>c.textContent==="Stale name").length,
                            never:strip.textContent.includes("Never cleared"),
                            quiet:strip.textContent.includes("uninterrupted control also unnamed"),
                            fits:document.documentElement.scrollWidth<=innerWidth}
                    """,mode)
                    expected=dict(count=len(data["times"]),columns=1+len(groups),
                                  stale=sum(g["stale"] for g in groups),fits=True)
                    controls={r["guard"]:r["states"] for r in data["groups"] if r["mode"]=="control"}
                    expected["never"]=any(g["stale"]==data["resume"]-data["cut"] for g in groups)
                    expected["quiet"]=mode!="control" and any(
                        g["returned"] is None and g["stale"]<data["resume"]-data["cut"]
                        and g["guard"] in controls and "named" not in controls[g["guard"]][data["resume"]:]
                        for g in groups)
                    if result!=expected:
                        raise RuntimeError(f"{mode} returned {result}, expected {expected}")
                    print(js("return innerWidth"),mode,result["stale"],flush=True)
        finally:
            request(base,"DELETE")


if __name__=="__main__":
    check(*sys.argv[1:])
