"""Exercise training drafts, correction, skip and export in a disposable Firefox session."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

from PIL import Image

from browser_reconnect import port, process, request, wait_for
from dashboard import Store
from detector_dataset import examples, export
from reviewed_dataset import ensure_roles, freeze_receipt


def fixture(folder, server_port):
    config = dict(database=str(folder/"demo.sqlite3"), port=server_port, reserve_bytes=1024)
    (folder/"config.json").write_text(json.dumps(config))
    store = Store(config["database"],config)
    archive = folder/"recordings/instar"
    archive.mkdir(parents=True)
    drafts, days = [], {}
    zone = ZoneInfo("America/Denver")
    now = datetime.now(UTC) - timedelta(minutes=1)
    with store.connect() as db:
        ensure_roles(db)
        for i,color in enumerate(("green","blue","red")):
            instant = now - timedelta(days=i)
            days[instant.astimezone(zone).date().isoformat()] = "train" if i < 2 else "holdout"
            stream = BytesIO()
            Image.new("RGB",(1280,720),color).save(stream, "JPEG")
            data = stream.getvalue()
            key = sha256(data).hexdigest()
            freeze_receipt(db,days,zone,key,instant.isoformat())
            (archive/f"instar-{instant:%Y%m%dT%H%M%S%fZ}-13-{key}.jpg").write_bytes(data)
            drafts.append(dict(source=key,state="complete",targets=[[128,72,640,360]]))
    (folder/"scene-drafts.json").write_text(json.dumps(drafts))
    return store, days, drafts


def check(folder):
    server_port, driver_port = port(), port()
    app = f"http://127.0.0.1:{server_port}"
    driver = f"http://127.0.0.1:{driver_port}"
    store,days,drafts = fixture(folder,server_port)
    command = ["geckodriver","--port",str(driver_port)]
    snap = Path.home()/"snap/firefox/common"
    if snap.is_dir():
        command.extend(["--profile-root",str(snap)])
    with process([sys.executable,"dashboard.py","--config",str(folder/"config.json")]), process(command):
        wait_for(lambda:request(app+"/api/stills?mode=drafts"),"No dashboard")
        wait_for(lambda:request(driver+"/status"),"No Firefox driver")
        caps = {"browserName":"firefox","moz:firefoxOptions":{"args":["-headless"]}}
        session = request(driver+"/session","POST",{"capabilities":{"alwaysMatch":caps}})
        base = driver+"/session/"+session["value"]["sessionId"]

        def js(code):
            return request(base+"/execute/sync","POST",{"args":[],
                "script":"const el=id=>document.getElementById(id);"+code})["value"]

        def ready(count):
            wait_for(lambda:js(f"return el('still-choice').length==={count} && !el('draft-load').disabled"),
                     "Draft not ready")

        try:
            request(base+"/url","POST",{"url":app+"/#drafts"})
            ready(2)
            js("el('draft-load').click(); el('draft-skip').click()")
            ready(1)
            if export(store,days)["samples"]:
                raise RuntimeError("Skipped scene leaked into export")
            js("""
              el('draft-load').click();
              const c=el('still-canvas'), r=c.getBoundingClientRect();
              c.setPointerCapture=()=>{};
              for (const [type,d] of [['pointerdown',.25],['pointerup',.75]])
                c.dispatchEvent(new PointerEvent(type,{pointerId:1,clientX:r.x+d*r.width,clientY:r.y+d*r.height}));
              const replace=[...el('scene-boxes').querySelectorAll('button')].find(b=>b.textContent==='Replace 1');
              if (!replace || !el('draft-save').disabled) throw Error("Bad pending selection");
              replace.click();
              el('draft-save').click();
            """)
            wait_for(lambda:js("return !el('still-choice').length && el('still-canvas').hidden"),"No advance")
            request(base+"/refresh","POST",{})
            ready(1)
            if drafts[0]["source"] not in js("return el('still-choice').value"):
                raise RuntimeError("Skipped draft did not return")
            manifest = export(store,days)
            sample, = manifest["samples"]
            (raw,labels), = examples(store,manifest,"train")
            if (sample["session"] != drafts[1]["source"] or sample["revision"] != 1
                    or sha256(raw).hexdigest() != sample["session"] or labels != [[0,.5,.5,.5,.5]]
                    or store.crops.page() or export(store,days) != manifest):
                raise RuntimeError("Incorrect or unstable export")
            print("Two training drafts, one held out. Skip survived refresh. One corrected scene "
                  "exported twice with identical version, JPEG digest and labels. No identity crops.")
        finally:
            request(base,"DELETE")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check(Path(directory))
