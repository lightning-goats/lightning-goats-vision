"""Exercise hidden suggestions on synthetic pixels in a private Firefox profile."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

from browser_reconnect import port, process, request, wait_for
from dashboard import Store
from masked_review import batch, submit
from recognition_demo import png
from reviewed_dataset import ensure_roles, freeze_receipt


def check(folder):
    store = Store(folder/"demo.sqlite3")
    app_port, driver_port = port(), port()
    app = f"http://127.0.0.1:{app_port}"
    driver = f"http://127.0.0.1:{driver_port}"
    config = folder/"server.json"
    config.write_text(json.dumps(dict(database=str(store.path),port=app_port)))
    day = "2025-03-04"
    stamp = day+"T18:00:00Z"
    (folder/"recording-days.json").write_text(json.dumps({day:"train"}))
    key,_ = store.crops.add(png((70,80,90)),dict(source="approved-recording",session="fixture",
                             track="1",captured_utc=stamp),100000,0)
    with store.connect() as db:
        ensure_roles(db)
        freeze_receipt(db,{day:"train"},ZoneInfo("America/Denver"),"fixture",stamp)
        version = batch(db,day)["version"]
    submit(store,day,version,["Newton"])
    cmd = ["geckodriver","--port",str(driver_port)]
    snap = Path.home()/"snap/firefox/common"
    if snap.is_dir():
        cmd.extend(["--profile-root",str(snap)])
    with process([sys.executable,"dashboard.py","--config",str(config)]),process(cmd):
        wait_for(lambda:request(app+"/api/dataset"),"Demo unavailable")
        wait_for(lambda:request(driver+"/status"),"No driver")
        caps = {"browserName":"firefox","moz:firefoxOptions":{"args":["-headless"]}}
        base = driver+"/session/"+request(driver+"/session","POST",{"capabilities":{"alwaysMatch":caps}})["value"]["sessionId"]
        def js(script):
            return request(base+"/execute/sync","POST",{"args":[],"script":"const el=id=>document.getElementById(id);"+script})["value"]
        def expect(message):
            wait_for(lambda:js(f"return el('dataset-status').textContent.includes('{message}')"),message)
        try:
            request(base+"/url","POST",{"url":app+"/"})
            expect("1 awaiting review")
            wait_for(lambda:js(f"return el('queue-item').value === '{key}' && !el('labels').children[0].disabled"),"Missing crop")
            if not js("return el('visual-suggestion').hidden && !el('suggestion-cue').textContent"):
                raise RuntimeError("Unexpected visible hint")
            for name,status in [("Nova","1 disagreed"),("Newton","1 agreed")]:
                wait_for(lambda:js("return !el('labels').children[0].disabled"),"Edit unavailable")
                js(f"[...el('labels').children].find(b=>b.textContent.endsWith(' · {name}')).click()")
                expect(status)
            print("Private suggestion hidden, disagreement and correction displayed")
        finally:
            request(base,"DELETE")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
