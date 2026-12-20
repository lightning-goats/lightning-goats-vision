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
            for seq in (0,1):
                value=dict(simulated=False,tracks=[],seq=seq)
                path.write_text(json.dumps(value))
                self.assertEqual(json.loads(ws.recv(timeout=1)),value)
                with self.assertRaises(TimeoutError):
                    ws.recv(timeout=.18)
                path.write_text('{"simulated":true}')
                self.assertEqual(ws.recv(timeout=1),"null")
