"""Synthetic annotation workflow plus optional read-only check on the Dell."""
from pathlib import Path
import json
import sys
import tempfile
from browser_reconnect import process,request,port,wait_for


def check(folder,live=None,event=None):
    from tests.test_clip_review import fixture
    from tests.test_clip_metrics import synthetic_run,mark
    store,key=fixture(folder)
    synthetic_run(store,key)
    for i in range(1,12):
        mark(store,key,i)
    server_port,driver_port=port(),port()
    app=f"http://127.0.0.1:{server_port}"
    driver=f"http://127.0.0.1:{driver_port}"
    config=folder/"server.json"
    config.write_text(json.dumps(dict(database=str(store.path),port=server_port)))
    cmd=["geckodriver","--port",str(driver_port)]
    snap=Path.home()/"snap/firefox/common"
    if snap.is_dir():
        cmd.extend(["--profile-root",str(snap)])
    with process([sys.executable,"dashboard.py","--config",str(config)]),process(cmd):
        wait_for(lambda:request(app+"/api/clips"),"Missing demo")
        wait_for(lambda:request(driver+"/status"),"No driver")
        caps={"browserName":"firefox","moz:firefoxOptions":{"args":["-headless"]}}
        base=driver+"/session/"+request(driver+"/session","POST",{"capabilities":{"alwaysMatch":caps}})["value"]["sessionId"]
        def js(script):
            return request(base+"/execute/sync","POST",{"args":[],"script":"const by=id=>document.getElementById(id);"+script})["value"]
        def ready():
            wait_for(lambda:js("return !by('name').disabled"),"No frame")
        try:
            # Open a specific sample without relying on the order of the recording list.
            item=request(app+"/api/clips/"+key+"/7")
            for session,frame_hash,expected in (
                    (key,item["hash"],"Saved"),("b"*64,item["hash"],"unavailable"),
                    (key,"0"*64,"changed")):
                request(base+"/url","POST",{"url":app+"/clips#clip="+session+"&frame=7&hash="+frame_hash})
                wait_for(lambda:js("return by('status').textContent.includes('"+expected+"')"),"Frame link")
                if expected=="Saved":
                    if not js("return by('counter').textContent.startsWith('8 /')"):
                        raise RuntimeError("Wrong linked frame")
                elif not js("return by('name').disabled && by('empty').disabled"):
                    raise RuntimeError("Unexpected fallback frame")
                request(base+"/url","POST",{"url":"about:blank"})
            print("Linked frame, missing clip and stale frame checks passed")
            request(base+"/url","POST",{"url":app+"/clips"})
            ready()
            js("""
              const c=by('frame'),r=c.getBoundingClientRect();
              c.setPointerCapture=()=>{};by('name').value='Newton';
              for(const [type,f] of [['pointerdown',.25],['pointerup',.75]])
                c.dispatchEvent(new PointerEvent(type,{isPrimary:true,clientX:r.left+r.width*f,clientY:r.top+r.height*f}));
              by('neighbors').open=true;
              for (const [i,value] of [[0,'still'],[1,'occluded']]) {
                const pick=by('boxes').querySelectorAll('select')[i];
                pick.value=value;pick.dispatchEvent(new Event('change'));
              }
              by('crossing').value='no';by('crossing').dispatchEvent(new Event('change'));
              if(!by('next').disabled || by('save').disabled)throw Error("Edit availability");
              by('save').click();
            """)
            wait_for(lambda:js("return by('status').textContent.includes('revision 1')"),"Not saved")
            wait_for(lambda:js("return by('scores').querySelectorAll('tr').length===7"),"Missing tracking scores")
            wait_for(lambda:js("return by('context').querySelector('img')?.naturalWidth===960 && by('scores').textContent.includes('Partly hidden · 1')"),"Missing adjacent view or annotation")
            js("""const b=[...by('scores').querySelectorAll('button')].find(x=>x.textContent.startsWith('Crossing'));
                  b.click();""")
            ready()
            if not js("return by('counter').textContent.startsWith('5 /') && by('crossing').value==='yes'"):
                raise RuntimeError("Wrong crossing frame")
            wait_for(lambda:js("return by('scores').textContent.includes('2 missed')"),"Miss counts absent")
            js("""[...by('scores').querySelectorAll('button')].find(b=>b.textContent==='Missed · frame 8').click()""")
            ready()
            if not js("return by('counter').textContent.startsWith('8 /')"):
                raise RuntimeError("Wrong detector miss")
            print("Detection counts and jump to missed goat passed")
            js("""[...by('scores').querySelectorAll('button')].find(b=>b.textContent==='Still · 1').click()""")
            ready()
            url=app+"/api/clips/"+key+"/0"
            row=request(url)
            if row["boxes"][0]["name"]!="Newton" or any(abs(a-b)>3 for a,b in zip(row["boxes"][0]["box"],[320,180,960,540])):
                raise RuntimeError("Wrong source coordinates")
            from clip_review import frame
            frame(store,key,0,edit=dict(revision=1,hash=row["hash"],boxes=[]))
            if not js("return [...by('boxes').querySelectorAll('select')].map(s=>s.value).join(',')==='still,occluded' && by('position').value==='0'"):
                raise RuntimeError("Condition jump or saved selection missing")
            print("Motion, visibility and adjacent frame passed")
            js("by('boxes').querySelector('button').click();by('empty').click()")
            wait_for(lambda:js("return by('status').textContent.includes('Conflict')"),"Stale write")
            js("by('reload').click()")
            ready()
            if not js("return by('status').textContent.includes('revision 2') && !by('boxes').children.length"):
                raise RuntimeError("Reload failed")
            print("Synthetic save, conflict and recovery passed")
            if live:
                request(base+"/url","POST",{"url":live+"/clips"})
                ready()
                for width in (1280,480):
                    request(base+"/window/rect","POST",{"width":width,"height":850})
                    js("const p=by('position');p.value=p.max;p.dispatchEvent(new Event('change'))")
                    ready()
                    print(js("return [by('counter').textContent,document.documentElement.scrollWidth,innerWidth,by('status').textContent]"))
                if event:
                    for width in (1280,480):
                        request(base+"/window/rect","POST",{"width":width,"height":850})
                        request(base+"/url","POST",{"url":live+"/#run="+event})
                        wait_for(lambda:js("return by('experiment').querySelectorAll('a[href^=\"/clips#clip=\"]').length>=2"),"No events",10)
                        link=js("return by('experiment').querySelectorAll('a[href^=\"/clips#clip=\"]')[1].href")
                        if not link.startswith(live+"/clips#clip="):
                            raise RuntimeError("Wrong event origin")
                        request(base+"/url","POST",{"url":link})
                        ready()
                        if not js("return Number(by('position').value)===Number(new URLSearchParams(location.hash.slice(1)).get('frame')) && document.documentElement.scrollWidth<=innerWidth"):
                            raise RuntimeError("Linked recording position or layout")
                        print(width,js("return by('counter').textContent"))
        finally:
            request(base,"DELETE")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp),*sys.argv[1:])
