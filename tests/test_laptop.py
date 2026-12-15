"""Exercise the same HTTP exchanges as /laptop with no camera files or camera requests."""

from http.client import HTTPConnection
import json
from pathlib import Path
from socket import socket
import subprocess
import sys
import tempfile
import time
from unittest import TestCase

from dashboard import ROOT, Store
from recognition import run
from recognition_demo import fixture


class LaptopTest(TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        database = Path(folder) / "reviews.sqlite"
        self.store = Store(database, {"reserve_bytes": 0})
        manifest, embeddings, images = fixture()
        for sample in manifest["samples"]:
            if sample["split"] == "holdout":
                meta = {"source": "synthetic", "session": sample["session"],
                        "track": sample["related_group"], "captured_utc": sample["day"] + "T00:00:00Z"}
                self.store.crops.add(images[sample["id"]], meta, 10000, 0)
        for threshold in (.70, .98):
            self.store.import_recognition(run(manifest, embeddings, {
                "minimum_similarity": threshold, "margin": .12}, "test"))
        with socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        settings = Path(folder) / "config.json"
        settings.write_text(json.dumps({"database": str(database), "port": self.port}))
        self.server = subprocess.Popen([sys.executable, "dashboard.py", "--config", str(settings)],
                                       cwd=ROOT, stdout=subprocess.DEVNULL)
        self.addCleanup(self.server.wait, 5)
        self.addCleanup(self.server.terminate)
        for _ in range(100):
            if self.server.poll() is not None:
                self.fail("Test dashboard exited")
            try:
                self.request("/laptop")
                break
            except ConnectionRefusedError:
                time.sleep(.05)
        else:
            self.fail("Test dashboard unavailable")

    def request(self, path, payload=None, expected=200):
        client = HTTPConnection("127.0.0.1", self.port, timeout=4)
        try:
            if payload is None:
                client.request("GET", path)
            else:
                client.request("POST", path, json.dumps(payload), headers={
                    "Origin": f"http://127.0.0.1:{self.port}", "Content-Type": "application/json"})
            response = client.getresponse()
            self.assertEqual(response.status, expected)
            if path == "/api/events":
                ticks = []
                while len(ticks) < 2:
                    line = response.readline()
                    self.assertTrue(line)
                    if line.startswith(b"data: "):
                        ticks.append(json.loads(line[6:])["tick"])
                self.assertLess(*ticks)
                return
            raw = response.read()
            return json.loads(raw) if response.headers.get_content_type() == "application/json" else raw
        finally:
            client.close()

    def test_correction_conflict_reconnect_and_offline_comparison(self):
        self.assertEqual(self.request("/api/camera")["state"], "unavailable")
        self.assertIn(b"Run review check", self.request("/laptop"))
        runs = [item["recognition"] for item in self.request("/api/experiments") if "recognition" in item]
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[0]["evaluation_set"], runs[1]["evaluation_set"])
        self.assertEqual(sorted(len(run["failures"]) for run in runs), [1, 5])
        for report in runs:
            for failure in report["failures"]:
                self.assertTrue(self.request("/api/crops/" + failure["crop_id"] + "/image").startswith(b"\x89PNG"))
        self.request("/api/events")
        path = "/api/review"
        self.request(path, {"label": "Cosmo", "revision": 0})
        corrected = self.request(path, {"label": "Nova", "revision": 1})
        first = self.request(path + "/export")
        self.assertEqual(self.request(path, {"label": "Rowan", "revision": 1}, 409), corrected)
        self.assertEqual(self.request(path, {"action": "undo", "revision": 2})["label"], "Cosmo")
        saved = self.request(path, {"label": "Nova", "revision": 3})
        self.request("/api/events")
        self.assertEqual(self.request(path), saved)
        final = self.request(path + "/export")
        self.assertEqual(final, self.store.export_fixture())
        self.assertNotEqual(first["dataset_version"], final["dataset_version"])
        self.assertEqual(final["samples"][0]["revision"], 4)
        self.assertEqual(final["samples"][0]["label"], "Nova")
        self.assertFalse(final["training_eligible"])
