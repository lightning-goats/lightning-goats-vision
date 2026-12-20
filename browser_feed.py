"""Isolated Firefox feed interruption trial with a delayed old result and fresh recovery."""
import json
from pathlib import Path
import sys
import time

from browser_cuts import HOOK, CHECK
from browser_reconnect import port, process, request, wait_for

SERVER = """
import sys, threading, time
from pathlib import Path
import overlay
from feed_mailbox import FeedMailbox
from PIL import Image
from reader_trial import Feed
from shadow_detection import Consumer
from types import SimpleNamespace

marker = Path(sys.argv.pop())
wake = sys.argv.pop()=="wake"
box = FeedMailbox(simulated=True)


def produce():
    input_feed = Feed()
    epochs = []
    worker = Consumer(input_feed,None,5,track=True,visual_guard=True,
                      on_reset=lambda:epochs.append(box.reset()))
    image = Image.new("RGB",(640,360),"grey")
    detector = SimpleNamespace(detect=lambda *a,**kw:[])
    first = box.reset()
    tag = dict(id="1",name="Nova",box=[.45,.68,.1,.18])
    while not marker.exists():
        box.publish(first,time.time_ns()//1000000,[tag],[])
        for _ in range(100):
            if marker.exists():
                break
            time.sleep(.001)
    # Inject a pair with advancing PTS but identical pixels at the marker.
    for i in range(2):
        worker.checked = time.monotonic()
        input_feed.accept(SimpleNamespace(to_image=lambda:image),worker.checked,.2*i)
        worker.process(detector)
    assert worker.records[-1]["interruption"]=="repeat"
    second, = epochs
    time.sleep(.08)
    if box.publish(first,time.time_ns()//1000000,[tag],[]):
        raise RuntimeError("Pre-cut generation accepted")
    marker.with_suffix(".rejected").touch()
    while not marker.with_suffix(".resume").exists():
        time.sleep(.01)
    while True:
        box.publish(second,time.time_ns()//1000000,[tag | {"id":"2"}],[])
        time.sleep(.1)

threading.Thread(target=produce,daemon=True).start()
overlay.main(mailbox=box,wake=wake)
"""


def trials(base,folder):
    def js(code):
        return request(base+"/execute/sync","POST",{"script":code,"args":[]})["value"]

    request(base+"/window/rect","POST",dict(width=1920,height=1166))
    for offset in (0,35,70):
        for mode in ("sample","wake"):
            marker = Path(folder)/f"feed-{offset}-{mode}"
            p = port()
            url = f"http://127.0.0.1:{p}"
            with process([sys.executable,"-c",SERVER,"--demo","--websocket","--port",str(p),
                          mode,str(marker)]):
                wait_for(lambda:request(url+"/geometry"),"No overlay",5)
                request(base+"/url","POST",{"url":url+"/preview"})
                js(HOOK)
                wait_for(lambda:js("return audit.seen"),"No initial tag",5)
                old = js("""return JSON.parse(document.querySelector('canvas').dataset.sample)[0]""")
                time.sleep(offset/1000)
                cut = time.time_ns()//1000000
                marker.touch()
                wait_for(lambda:js("return audit.blank"),"Missing clear",3)
                wait_for(marker.with_suffix(".rejected").exists,"Old packet accepted",3)
                time.sleep(.65)
                after = js(CHECK)
                elapsed = after["blank"]-cut
                if (not 0<=elapsed<650 or after["restored"] or after["ink"] or not after["marker"]
                        or (after["width"],after["height"])!=(1920,1080)):
                    raise RuntimeError(f"Unexpected stale pixels or timing {after} {elapsed}")
                marker.with_suffix(".resume").touch()
                wait_for(lambda:js("return audit.restored"),"No recovery",4)
                new = js("""return JSON.parse(document.querySelector('canvas').dataset.sample)[0]""")
                if old==new:
                    raise RuntimeError("Old epoch recovered")
                print(json.dumps(dict(mode=mode,offset_ms=offset,clear_ms=elapsed,
                                      late_rejected=True,recovered=True)),flush=True)
