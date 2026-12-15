from datetime import UTC, datetime
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener

from dashboard import ROOT, Store, dispatch
import vision_control as control


class ControlTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.control = self.root / "control.json"
        self.enterContext(patch.object(control, "CONTROL", self.control))

    def test_disabled_until_deliberate_resume_and_overlay_restart(self):
        running = control.OverlayGate()
        self.assertTrue(running.allows_output())
        control.set_mode("disabled")
        self.assertFalse(running.allows_output())
        restarted = control.OverlayGate()
        self.assertFalse(restarted.allows_output())
        self.assertFalse(control.collection_allowed())
        self.assertEqual(self.control.stat().st_mode & 0o077, 0)
        control.set_mode("collection")
        self.assertTrue(control.collection_allowed())
        self.assertFalse(running.allows_output())
        self.assertFalse(restarted.allows_output())
        self.assertTrue(control.OverlayGate().allows_output())
        self.control.write_text("{")
        self.assertFalse(control.collection_allowed())
        self.assertFalse(control.OverlayGate().allows_output())
        with self.assertRaises(ValueError):
            control.set_mode("live")

    def test_read_only_status_while_disabled(self):
        store = Store(self.root / "db.sqlite3")
        control.set_mode("disabled")
        initial = control.state()
        status = json.loads(dispatch(store, "GET", "/api/camera")[2])
        self.assertEqual(status["collection"], "disabled")
        for target in ("/api/camera", "/api/control", "/api/operations"):
            self.assertEqual(dispatch(store, "POST", target, b'{"mode":"collection"}')[0], 404)
        self.assertEqual(control.state(), initial)
        self.assertEqual(dispatch(store, "POST", "/api/review", b'{"label":"Nova","revision":0}')[0], 200)

    def test_loopback_stop_restart_and_resume(self):
        open_local = build_opener(ProxyHandler({})).open

        def start():
            launcher = ("from pathlib import Path; import sys, vision_control, overlay; "
                        "vision_control.CONTROL=Path(sys.argv.pop(1)); overlay.main()")
            process = subprocess.Popen([sys.executable, "-c", launcher, str(self.control),
                                        "--demo", "--port", "0"], cwd=ROOT, text=True,
                                       stdout=subprocess.PIPE)
            self.addCleanup(process.stdout.close)
            self.addCleanup(process.wait, 5)
            self.addCleanup(process.terminate)
            url = process.stdout.readline().strip().removeprefix("Overlay ")
            self.assertTrue(url.startswith("http://127.0.0.1:"))
            return process, url

        def response(url):
            with open_local(url + "-snapshot", timeout=2) as result:
                return result.status, result.read()

        process, preview = start()
        self.assertTrue(json.loads(response(preview)[1])["simulated"])
        with open_local(preview.removesuffix("preview") + "snapshot", timeout=2) as root:
            self.assertEqual(root.status, 204)
        control.set_mode("disabled")
        self.assertEqual(response(preview), (204, b""))
        process.terminate()
        process.wait(timeout=5)
        _, restarted = start()
        self.assertEqual(response(restarted), (204, b""))
        control.set_mode("collection")
        self.assertEqual(response(restarted), (204, b""))
        _, fresh = start()
        self.assertEqual(response(fresh)[0], 200)

    @unittest.skipUnless(find_spec("PIL"), "Install Pillow for cleanup test")
    def test_disabled_capture_still_cleans_up(self):
        import instar
        config = self.root / "instar.json"
        config.write_text("{}")
        (self.root / "config.json").write_text(json.dumps({"database": "db.sqlite3"}))
        folder = self.root / "recordings"
        folder.mkdir()
        old = time.time() - 9 * 86400
        image = folder / f"instar-20250101T010101000000Z-13-{sha256(b'old').hexdigest()}.jpg"
        image.write_bytes(b"old")
        os.utime(image, (old, old))
        status = self.root / "status.json"
        status.write_text(json.dumps({"state": "authentication paused", "updated": datetime.now(UTC).isoformat()}))
        control.set_mode("disabled")
        with patch.multiple(instar, ROOT=self.root, SETTINGS=config, FOLDER=folder, STATUS=status,
                            PASSWORD=self.root / "unused"), patch("instar.fetch") as fetch, \
                patch("sys.argv", ["instar.py", "--scheduled"]), patch("builtins.print"):
            instar.main()
        fetch.assert_not_called()
        self.assertFalse(image.exists())
        self.assertEqual(json.loads(status.read_text())["state"], "authentication paused")

