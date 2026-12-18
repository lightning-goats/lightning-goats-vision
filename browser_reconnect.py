"""Optional Firefox test. Drop a synthetic save acknowledgement in an isolated child."""

from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
FAULT = """
import os
import dashboard
original = dashboard.dispatch
def disconnected(store, method, path, *args):
    result = original(store, method, path, *args)
    if method == 'POST' and path.startswith('/api/crops/') and result[0] == 200:
        os._exit(73)
    return result
dashboard.dispatch = disconnected
dashboard.main()
"""


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(condition, message, seconds=20):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if condition():
                return
        except OSError:
            pass
        time.sleep(.2)
    raise RuntimeError(message)


@contextmanager
def process(args):
    child = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=10)


def request(url, method="GET", data=None):
    req = Request(url, method=method, headers={"Content-Type": "application/json"},
                  data=None if data is None else json.dumps(data).encode())
    with urlopen(req, timeout=45) as response:
        return json.load(response)


def check(folder):
    from dashboard import Store
    from recognition_demo import png
    store = Store(folder/"demo.sqlite3")
    crop, _ = store.crops.add(png((100, 130, 70)), {"source": "synthetic", "session": "offline",
        "track": "one", "captured_utc": "2025-01-01T00:00:00Z", "box":[20,30,70,60],
        "context_box":[10,10,110,110]}, 100000, 0, context=png((70,80,120)))
    server_port = port()
    app = f"http://127.0.0.1:{server_port}"
    config = folder/"config.json"
    config.write_text(json.dumps({"database": str(store.path), "port": server_port}))
    (folder/"recording-days.json").write_text('{"2025-01-01":"train"}')
    args = ["--config", str(config)]
    with process([sys.executable, "-c", FAULT, *args]) as server:
        wait_for(lambda: request(app+"/api/crops"), "Temporary dashboard unavailable")
        driver_port = port()
        driver = f"http://127.0.0.1:{driver_port}"
        command = ["geckodriver", "--port", str(driver_port)]
        snap = Path.home()/"snap/firefox/common"
        if snap.is_dir():
            command.extend(["--profile-root", str(snap)])
        with process(command):
            wait_for(lambda: request(driver+"/status"), "geckodriver unavailable")
            cap = {"browserName":"firefox", "moz:firefoxOptions":{"args":["-headless"]}}
            session = request(driver+"/session", "POST", {"capabilities":{"alwaysMatch":cap}})
            base = driver+"/session/"+session["value"]["sessionId"]

            def js(script):
                code = "const el=id=>document.getElementById(id);" + script
                return request(base+"/execute/sync", "POST", {"script":code,"args":[]})["value"]

            try:
                request(base+"/url", "POST", {"url":app+"/"})
                ready = f"el('queue-item').value === '{crop}' && !el('labels').children[1].disabled"
                wait_for(lambda: js("return "+ready), "Synthetic crop not ready")
                js("location.hash='detector-validation'")
                wait_for(lambda: js("return el('scene-support').textContent.includes('Validation · 0 scenes')"),
                         "Missing validation gap")
                (folder/"recording-days.json").unlink()
                js("loadSceneSupport()")
                wait_for(lambda: js("return el('scene-support').textContent.includes('counts unavailable')"),
                         "Stale detector counts")
                js("el('detector-validation').open=false")
                if not js("""
                  const status = el("shadow-state");
                  const frame = {mode:"sampling", samples:1, proposals:3, frame_age_ms:300};
                  showShadow(frame, performance.now()-355);
                  if (status.querySelector("span")) return false;
                  showShadow(frame, performance.now());
                  window.trialDetail = status.querySelector("span");
                  return window.trialDetail?.textContent.includes("3 boxes");
                """):
                    raise RuntimeError("Incorrect handling of shadow request delay")
                wait_for(lambda: js("return !window.trialDetail.isConnected"),
                         "Shadow boxes did not expire", seconds=1.3)
                js("""
                  const counts = {rendering_lag:{count:0,total:1800},encoding_lag:{count:0,total:1800},
                    network_drops:{count:2,total:1800}};
                  const row = {duration_s:60,metrics:counts,intervals:12,throttle_intervals:5,
                    peak_cpu_c:97,peak_gpu_c:73,min_free_mib:3400,longest_rise:3};
                  showObservation({start:new Date(),end:new Date(),state:'historical',observed:row,
                    stages:[{stage:'review-import',pairs:1,before:row,during:row,lag_exceeded:0,max_free_drop_mib:212}],
                    activations:{snapshots:0,'review-import':1},pairs:[{stage:'review-import',corroborated:true,
                    start:new Date(),before:row,during:row,lag_target_met:true,
                    change_pp:{rendering_lag:0,encoding_lag:0}}]});
                """)
                if not js("""return el('budget-state').textContent.includes('Historical samples') &&
                    el('budget-pairs').textContent.includes('CUDA result found') &&
                    el('budget-pairs').textContent.includes('212 MiB across the host') &&
                    el('budget-host').textContent.includes('3 consecutive intervals') &&
                    el('budget-pairs').textContent.includes('2/1800') &&
                    el('budget-host').textContent.includes('5/12')"""):
                    raise RuntimeError("Incorrect historical budget display")
                js("showObservation({state:'invalid or interrupted'})")
                if not js("return !el('budget-pairs').children.length && !el('budget-host').textContent"):
                    raise RuntimeError("Stale budget readings remained after interruption")
                print("Historical service comparison cleared on interruption.")
                js("""
                  const trial = {comparisons:3,scores:[2/3,.5,0]};
                  const empty = {comparisons:0,scores:[null,null,null]};
                  showCoverage({rows:[],samples:4,sessions:2,days:1,version:"fixture",appearance:[
                    {band:"apart",overall:trial,animals:[{name:"Nova",...trial},{name:"Rowan",...empty}]},
                    {band:"different_days",overall:empty,animals:[]}]});
                """)
                if not js("""return !el('appearance-audit').hidden &&
                    ['66.7%','0.0%','Untested','Different days · No eligible comparisons'].every(
                      s=>el('appearance-results').textContent.includes(s))"""):
                    raise RuntimeError("Incorrect appearance comparison")
                js("showCoverage({rows:[],newer_reviews:true,appearance:[{}]})")
                if not js("return el('appearance-audit').hidden && !el('appearance-results').children.length"):
                    raise RuntimeError("Stale appearance counts remained visible")
                print("Appearance comparison distinguished zero from missing and cleared on edit.")
                if not js("""
                    const meta={origin:"instar-snapshot",channel:13,score:.76,
                      frame_size:[1280,720],box:[426,241,1280,719]};
                    const test=(extra={},split="train")=>tileSizedReview({split,provenance:{...meta,...extra}});
                    return test() && test({box:[1,0,852,479]}) && !test({box:[429,241,1280,719]}) &&
                      !test({box:[426,240,1280,610]}) && !test({origin:"instar-manual"}) &&
                      !test({proposal:"visual inspection"}) && !test({},"validation") && !test({},"holdout");
                """):
                    raise RuntimeError("Tile review warning scope changed")
                print("Tile warning limited to training detector proposals at all four boundaries.")
                ref,_ = store.crops.add(png((60,80,90)), {"source":"synthetic","session":"reference",
                    "track":"other","captured_utc":"2024-12-31T12:00:00Z"},100000,0)
                if not js("const query="+json.dumps(crop)+",other="+json.dumps(ref)+";"+"""
                  const data = {split:"training-day retrieval", synthetic:false,
                    evaluation_set:"fixture",unknown_rejection:null,unknown_support:0,
                    per_goat:{Nova:{correct:0,named:0,support:1,precision:null,coverage:0,
                      detection_recall:null,abstention_rate:0}},
                    evidence:{Nova:{targets:{days:1,sessions:1,hour_spaced:1},
                      claims:{days:0,sessions:0,hour_spaced:0}}},
                    confusion:{Nova:{Dexter:1}},failure_count:1,
                    failures:[{actual:"Nova",shown:"Dexter",crop_id:query,
                      reference_id:other,margin:.0381}]};
                  const runs = ["run-left","run-right"].map(id=>{
                    el(id).replaceChildren(new Option(id,id));
                    return {id,title:id,recognition:data};
                  });
                  showComparison(runs);
                  const row = el("run-grid").querySelector("article > details:last-child > div");
                  const report = el("run-grid").textContent;
                  if (cropInterval(5,5)!=="5/5 (56.6%–100.0%)" ||
                      !report.includes("precision Unavailable · coverage 0/1 (0.0%–79.3%)") ||
                      !report.includes("1 at least one hour apart")) return false;
                  if (row.querySelector("img")) return false;
                  row.parentElement.open = true;
                  window.testPair = row.querySelector("details");
                  window.testPair.open = true;
                  return row.textContent.includes("Nova → Dexter") &&
                    row.textContent.includes("margin 0.038") &&
                    row.children[0].pathname==="/api/crops/"+query+"/image" &&
                    row.children[1].pathname==="/api/crops/"+other+"/image";
                """):
                    raise RuntimeError("Incorrect nearest example links")
                wait_for(lambda: js("""
                  const images = window.testPair.querySelectorAll("img");
                  const marker = window.testPair.querySelector("figure div span");
                  return images.length===2 && Array.from(images).every(im=>im.naturalWidth>0)
                    && images[0].src.endsWith("/context") && images[1].src.endsWith("/image")
                    && marker.style.left==="10%" && marker.style.top==="20%"
                    && marker.style.width==="50%" && marker.style.height==="30%"
                    && window.testPair.textContent.includes("now unreviewed")
                    && window.testPair.textContent.includes("Crop only");
                """), "Missing context marker or fallback crop")
                js("window.testPair.parentElement.parentElement.open=false")
                wait_for(lambda: js("return !window.testPair.querySelector('img')"),
                         "Closed comparison retained images")
                print("Compared marked context with a crop-only reference and released both.")
                if not js("const crop="+json.dumps(crop)+";"+"""
                    const panel=el("experiment");
                    panel.replaceChildren();
                    const sample={id:crop,label:"Nova",captured:"2025-01-01T12:00:00Z"};
                    showReferences([{query:sample,shown:"Cosmo",receipts:3,groups:1,
                      examples:Array(3).fill({...sample,label:"Cosmo",group:1})}]);
                    if (!panel.textContent.includes("Nova → Cosmo · 3 receipts · 1 group") ||
                        panel.querySelectorAll(".reference-strip a img").length!==4 ||
                        !panel.textContent.includes("Group 1 · Cosmo")) return false;
                    panel.replaceChildren();
                    showBorderCases([{id:crop,actual:"Cosmo",before:null,after:"Dexter"}]);
                    const ok=panel.textContent.includes("Original unnamed → Corners excluded Dexter") &&
                      panel.querySelector("a").pathname==="/api/crops/"+crop+"/image";
                    panel.replaceChildren();
                    return ok;
                """):
                    raise RuntimeError("Paired crop change link missing")
                from identity_replay import comparison
                js("showIdentityCases("+json.dumps(comparison())+")")
                summary = js("""
                  const section=el('experiment');
                  const select=section.querySelector('select');
                  const first=section.textContent;
                  select.selectedIndex=1;
                  select.dispatchEvent(new Event('change'));
                  return [first,section.textContent,
                    Array.from(section.querySelectorAll('tr')).slice(1)
                      .filter(r=>r.cells[4].textContent.includes('wrong')).length];
                """)
                if "600 → 0 ms" not in summary[0] or "1600 → 1000 ms" not in summary[1] or summary[2]!=5:
                    raise RuntimeError("Incorrect synthetic identity comparison")
                print("Identity comparison retained the five wrong updates in the longer burst.")
                from merge_replay import timeline, compare
                cases = timeline(compare())[-1:]
                js("el('experiment').replaceChildren();showMergeCases("+json.dumps(cases)+")")
                if not js("return el('experiment').textContent.includes('17 → 8 of 30')"):
                    raise RuntimeError("Merge comparison hid the departure coverage loss")
                print("Departure coverage loss shown even with zero unsafe names.")
                js("el('labels').children[1].click()")
                if server.wait(timeout=10) != 73:
                    raise RuntimeError("Fault was not injected after commit")
                wait_for(lambda: js("return el('labels').children[1].disabled && "
                                    "el('review-status').textContent.includes('Stale')"), "No stale indication")
                with process([sys.executable, "dashboard.py", *args]):
                    wait_for(lambda: js("return "+ready+" && el('review-status').textContent.includes('Nova')"),
                             "Crop did not recover")
                    saved = request(app+"/api/crops/"+crop)
                    if saved["label"] != "Nova" or saved["revision"] != 1:
                        raise RuntimeError("Lost or repeated edit")
                    print("Recovered same synthetic crop and Nova revision 1 after lost acknowledgement.")
            finally:
                request(base, "DELETE")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        check(Path(folder))
