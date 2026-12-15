from base64 import b64decode
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest

from dashboard import NAMES, Store, dispatch, replay


class DashboardTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "review.sqlite3"
        self.store = Store(self.path)

    def route(self, method, path, payload=None):
        status, kind, body = dispatch(self.store, method, path, json.dumps(payload).encode())
        return status, json.loads(body) if kind == "application/json" else body

    def test_replay(self):
        self.assertEqual(tuple(track["name"] for track in replay(2)["tracks"]), NAMES)
        self.assertEqual(replay(0), replay(100) | {"tick": 0})
        self.assertNotEqual(replay(0)["tracks"], replay(5)["tracks"])
        self.assertEqual(sum(track["name"] is None for track in replay(25)["tracks"]), 2)
        for tick, status in [(65, "missing data"), (85, "disconnected")]:
            self.assertEqual(replay(tick)["status"], status)
            self.assertFalse(replay(tick)["tracks"])
        self.assertEqual(len(replay(95)["tracks"]), 5)

    def test_persistent_label_and_conflict(self):
        self.assertEqual(self.route("GET", "/api/review")[1]["revision"], 0)
        self.assertEqual(self.route("POST", "/api/review", {"label": "Cosmo", "revision": 0})[0], 200)
        self.store = Store(self.path)
        self.assertEqual(self.route("GET", "/api/review")[1]["label"], "Cosmo")
        status, current = self.route("POST", "/api/review", {"label": "Nova", "revision": 0})
        self.assertEqual((status, current["label"]), (409, "Cosmo"))
        self.assertEqual(self.route("POST", "/api/review", {"label": "Nova", "revision": 1})[0], 200)
        self.assertEqual(self.route("GET", "/api/review")[1]["label"], "Nova")

    def test_edit_undo_reapply_and_versioned_export(self):
        def edit(label, revision):
            return self.route("POST", "/api/review", {"label": label, "revision": revision})

        def undo(revision):
            return self.route("POST", "/api/review", {"action": "undo", "revision": revision})

        self.assertEqual(undo(0)[0], 400)
        self.assertEqual(edit("Cosmo", 0)[0], 200)
        self.assertEqual(edit("Nova", 1)[0], 200)
        corrected = self.store.export_fixture()
        self.assertEqual(undo(1)[0], 409)
        self.assertEqual(undo(2)[1]["label"], "Cosmo")
        self.assertEqual(edit("Nova", 3)[0], 200)
        resumed = Store(self.path).export_fixture()
        self.assertEqual(self.route("GET", "/api/review/export"), (200, resumed))
        self.assertEqual(self.route("POST", "/api/review/export", {"label": "Cosmo"})[0], 404)
        self.assertEqual(resumed["samples"][0]["label"], "Nova")
        self.assertEqual(resumed["samples"][0]["revision"], 4)
        self.assertFalse(resumed["training_eligible"])
        self.assertNotEqual(resumed["dataset_version"], corrected["dataset_version"])
        self.assertEqual(resumed, self.store.export_fixture())
        self.assertEqual(edit("Defer", 4)[0], 200)
        self.assertEqual(self.store.export_fixture()["samples"], [])

    def test_concurrent_reviews(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda label: self.store.label(label, 0), ["Cosmo", "Nova"]))
        self.assertEqual(sum(saved for saved, _ in results), 1)

    def test_crop_ingest_review_filter_and_export(self):
        image = b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0"
                          "lEQVR42mP8/x8AAwMCAO+/lMcAAAAASUVORK5CYII=")
        provenance = {"source": "synthetic", "session": "test", "track": "1",
                      "captured_utc": "2026-12-15T00:00:00Z"}
        with self.assertRaisesRegex(ValueError, "storage limit"):
            self.store.crops.add(image, provenance, len(image) - 1, 0)
        with self.assertRaisesRegex(ValueError, "storage limit"):
            self.store.crops.add(image, provenance, len(image), 2**63)
        crop_id, inserted = self.store.crops.add(image, provenance, len(image), 0)
        self.assertTrue(inserted)
        self.assertEqual(self.store.crops.add(image, provenance, len(image), 0), (crop_id, False))
        path = "/api/crops/" + crop_id
        self.assertEqual(self.route("GET", path + "/image"), (200, image))
        self.assertEqual(len(self.route("GET", "/api/crops?status=pending")[1]), 1)
        self.assertEqual(self.route("POST", path, {"label": "Nova", "revision": 0})[0], 200)
        self.assertEqual(self.route("POST", path, {"label": "Cosmo", "revision": 0})[0], 409)
        self.assertEqual(self.route("GET", "/api/crops?status=pending")[1], [])
        self.assertEqual(len(self.route("GET", "/api/crops?status=reviewed")[1]), 1)
        self.assertEqual(self.route("POST", path, {"action": "undo", "revision": 1})[1]["label"], None)
        self.assertEqual(self.route("POST", path, {"label": "Nova", "revision": 2})[0], 200)
        export = Store(self.path).crops.export()
        self.assertEqual(export["samples"][0]["label"], "Nova")
        self.assertEqual(export["samples"][0]["revision"], 3)
        self.assertFalse(export["samples"][0]["training_eligible"])
        self.assertEqual(export, self.store.crops.export())

    def test_routes(self):
        for path in ["/", "/app.js", "/style.css", "/api/project", "/api/preview",
                     "/laptop", "/comparison.js", "/laptop.js"]:
            self.assertEqual(self.route("GET", path)[0], 200)
        self.assertEqual(self.route("POST", "/api/review", {"label": "Invalid", "revision": 0})[0], 400)
        self.assertEqual(self.route("POST", "/api/experiments")[0], 404)
        self.assertEqual(self.route("GET", "/overlay")[0], 404)
        _, reports = self.route("GET", "/api/experiments")
        for report in reports:
            self.assertEqual(self.route("GET", "/api/experiments/" + report["id"]), (200, report))


if __name__ == "__main__":
    unittest.main()
