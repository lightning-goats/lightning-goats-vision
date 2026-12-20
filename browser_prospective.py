"""Read-only Firefox check of a private paired validation report."""
from pathlib import Path
import sys

from browser_reconnect import port,process,request,wait_for


def check(origin,key):
    rows=request(origin+"/api/experiments/"+key)["paired_fit"]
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
              strip=document.getElementById('paired-fit-images'),
              [rule,filter,goat]=root.querySelectorAll("select");"""
            return request(base+"/execute/sync","POST",{"args":list(args),"script":setup+script})["value"]
        try:
            request(base+"/url","POST",{"url":origin+"/#run="+key})
            wait_for(lambda:js("return !!strip"),"Missing report",30)
            for width in (1280,480):
                request(base+"/window/rect","POST",{"width":width,"height":850})
                for method,identity,mode in (("agreement","Rowan","Withheld"),
                                              ("agreement","Cosmo","Withheld"),
                                              ("ridge","","Wrong names"),
                                              ("daily","","Changed")):
                    def selected(r):
                        pair=r[method]
                        if mode=="Changed":
                            return pair["base"]!=pair["assisted"]
                        if mode=="Wrong names":
                            return any(n not in ("Abstain",r["actual"]) for n in pair.values())
                        return r["actual"]==identity and "Abstain" in pair.values()
                    expected=[r["id"] for r in rows if selected(r)]
                    actual=js("""
                        rule.value=arguments[0];goat.value=arguments[1];filter.value=arguments[2];
                        rule.dispatchEvent(new Event('change'));
                        root.querySelector('details').open=true;
                        return [...strip.querySelectorAll('a')].map(a=>a.pathname.split('/')[3])
                    """,method,identity,mode)
                    if actual!=expected:
                        raise RuntimeError("Incorrect validation examples")
                    wait_for(lambda:js("return [...strip.querySelectorAll('img')].every(i=>i.naturalWidth>0)"),
                             "Unavailable validation image")
                    if not js("""return root.querySelectorAll('tbody tr').length===19 &&
                        [...strip.querySelectorAll('a')].every(a=>a.origin===location.origin) &&
                        document.documentElement.scrollWidth<=innerWidth"""):
                        raise RuntimeError("Layout, origin or matrix error")
                    print(js("return innerWidth"),method,identity,mode,len(actual),flush=True)
        finally:
            request(base,"DELETE")


if __name__=="__main__":
    check(*sys.argv[1:])
