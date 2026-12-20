import json
from pathlib import Path
import sys
import tempfile
import unittest
from urllib.request import urlopen

from browser_reconnect import port, process, request, wait_for

try:
    from websockets.sync.client import connect
    from websockets.exceptions import ConnectionClosed, InvalidStatus
except ImportError:
    connect = None


@unittest.skipIf(connect is None,"Install optional obs-stats.lock for WebSocket integration")
class SocketTest(unittest.TestCase):
    def start(self,*args):
        p=port()
        self.http=f"http://127.0.0.1:{p}"
        self.ws=f"ws://127.0.0.1:{p}"
        self.enterContext(process([sys.executable,"overlay.py","--websocket","--port",str(p),*args]))
        wait_for(lambda:request(self.http+"/geometry"),"No overlay",5)
        with urlopen(self.http+"/geometry",timeout=3) as r:
            self.assertEqual(r.headers["X-Overlay-Updates"],"websocket")

    def test_isolation(self):
        self.start("--demo")
        for origin in (None,"http://localhost:8790"):
            with self.assertRaises(InvalidStatus) as exc:
                connect(self.ws+"/stream",origin=origin,proxy=None)
            self.assertEqual(exc.exception.response.status_code,403)
        with connect(self.ws+"/stream",origin=self.http,proxy=None) as ws:
            self.assertEqual(ws.recv(timeout=1),"null")
            ws.send("edit")
            with self.assertRaises(ConnectionClosed):
                ws.recv(timeout=1)
            self.assertEqual(ws.close_code,1008)
        with connect(self.ws+"/preview-stream",origin=self.http,proxy=None) as ws:
            first=json.loads(ws.recv(timeout=1))
            second=json.loads(ws.recv(timeout=1))
            self.assertTrue(first["simulated"])
            self.assertEqual(first["epoch"],second["epoch"])
            self.assertGreater(second["seq"],first["seq"])

    def test_file_clear_and_recovery(self):
        path=Path(self.enterContext(tempfile.TemporaryDirectory()))/"snapshot"
        self.start("--snapshot-file",str(path))
        with self.assertRaises(InvalidStatus):
            connect(self.ws+"/preview-stream",origin=self.http,proxy=None)
        with connect(self.ws+"/stream",origin=self.http,proxy=None) as ws:
            self.assertEqual(ws.recv(timeout=1),"null")
            from overlay import synthetic_snapshot
            named = synthetic_snapshot("example",1000,1,.8) | {"simulated":False}
            self.assertTrue(named["tracks"])
            path.write_text(json.dumps(named))
            with urlopen(self.http+"/snapshot",timeout=2) as r:
                self.assertEqual(r.status,204)
            for seq in (0,1):
                value=dict(simulated=False,tracks=[],seq=seq)
                path.write_text(json.dumps(value))
                self.assertEqual(json.loads(ws.recv(timeout=1)),value)
                with self.assertRaises(TimeoutError):
                    ws.recv(timeout=.18)
                path.write_text('{"simulated":true}')
                self.assertEqual(ws.recv(timeout=1),"null")

    def test_scene_cut(self):
        import time
        from overlay import synthetic_snapshot
        from program_guard import fingerprint
        folder=Path(self.enterContext(tempfile.TemporaryDirectory()))
        pin=folder/"pin"
        pin.write_text(fingerprint("12345678-1234-1234-1234-123456789abc"))
        snapshot=folder/"snapshot"
        p=port()
        http=f"http://127.0.0.1:{p}"
        fixture="""
import overlay, obs_stats, time, sys
from pathlib import Path
from contextlib import nullcontext
folder=Path(sys.argv[-1]).parent
class Fake:
    def recv(self, timeout):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            if (folder/'cut').exists():
                return '{"op":5,"d":{"eventType":"CurrentProgramSceneChanged"}}'
            time.sleep(.001)
        raise TimeoutError
obs_stats.connection=lambda **kwargs:nullcontext(Fake())
obs_stats.read=lambda ws,name:dict(sceneUuid='12345678-1234-1234-1234-123456789abc')
overlay.main()
"""
        self.enterContext(process([sys.executable,"-c",fixture,"--websocket","--port",str(p),
                                   "--program-pin",str(pin),"--snapshot-file",str(snapshot)]))
        wait_for(lambda:request(http+"/geometry"),"No overlay",5)
        def publish():
            packet=synthetic_snapshot("example",time.time_ns()//1000000-800,1,.8)|{"simulated":False}
            snapshot.write_text(json.dumps(packet))
        with connect(f"ws://127.0.0.1:{p}/stream",origin=http,proxy=None) as ws:
            self.assertEqual(ws.recv(timeout=1),"null")
            publish()
            self.assertTrue(json.loads(ws.recv(timeout=1))["tracks"])
            start=time.monotonic()
            (folder/"cut").touch()
            self.assertEqual(ws.recv(timeout=1),"null")
            self.clear_ms=(time.monotonic()-start)*1000
            publish()
            with urlopen(http+"/snapshot",timeout=2) as r:
                self.assertEqual(r.status,204)

    def test_mailbox_program_guard_and_feed_restart(self):
        from program_guard import fingerprint
        folder=Path(self.enterContext(tempfile.TemporaryDirectory()))
        pin=folder/"pin"
        pin.write_text(fingerprint("12345678-1234-1234-1234-123456789abc"))
        p=port()
        http=f"http://127.0.0.1:{p}"
        fixture="""
from feed_mailbox import FeedMailbox
import obs_stats, overlay, threading, time, sys
from contextlib import nullcontext
from pathlib import Path
folder=Path(sys.argv[-1]).parent
class Fake:
    def recv(self,timeout):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            if (folder/'cut').exists():
                return '{}'
            time.sleep(.001)
        raise TimeoutError
obs_stats.connection=lambda **kwargs:nullcontext(Fake())
obs_stats.read=lambda ws,name:dict(sceneUuid='12345678-1234-1234-1234-123456789abc')
box=FeedMailbox(simulated=False)
def produce():
    for signal in ('publish','reset','recover','late'):
        while not (folder/signal).exists():
            time.sleep(.002)
        if signal=='reset':
            token=box.reset()
            continue
        if signal=='publish':
            token=box.reset()
            time.sleep(.01)
        assert box.publish(token,time.time_ns()//1000000,
                           [dict(name="Nova",id="a",box=[.4,.4,.1,.1])],[])
    (folder/'done').touch()
threading.Thread(target=produce,daemon=True).start()
overlay.main(mailbox=box)
"""
        self.enterContext(process([sys.executable,"-c",fixture,"--websocket","--port",str(p),
                                   "--program-pin",str(pin)]))
        wait_for(lambda:request(http+"/geometry"),"No overlay",5)
        def named(ws):
            packet=json.loads(ws.recv(timeout=1))
            if not packet["tracks"]:
                packet=json.loads(ws.recv(timeout=1))
            self.assertEqual(packet["tracks"][0]["name"],"Nova")
            return packet["epoch"]
        with connect(f"ws://127.0.0.1:{p}/stream",origin=http,proxy=None) as ws:
            self.assertEqual(ws.recv(timeout=1),"null")
            (folder/"publish").touch()
            old=named(ws)
            (folder/"reset").touch()
            empty=json.loads(ws.recv(timeout=1))
            self.assertEqual(empty["tracks"],[])
            self.assertNotEqual(empty["epoch"],old)
            (folder/"recover").touch()
            self.assertEqual(named(ws),empty["epoch"])
            (folder/"cut").touch()
            self.assertEqual(ws.recv(timeout=1),"null")
            (folder/"late").touch()
            wait_for((folder/"done").exists,"No late result",3)
            with urlopen(http+"/snapshot",timeout=2) as r:
                self.assertEqual(r.status,204)
