from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from dashboard import Store, dispatch
from recognition_demo import png


class ReviewQueueTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Path(directory.name) / "review.sqlite3")
        self.provenance = {
            "session": "test-session", "track": "1", "source": "approved-recording",
            "captured_utc": "2025-01-01T12:00:00Z", "conditions": ["near", "side"],
            "score": 0.9,
        }
        self.crop = png((20, 120, 40))
        self.context = png((50, 20, 80))

    def get(self, url):
        status, mime, data = dispatch(self.store, "GET", url)
        self.assertEqual(status, 200)
        return json.loads(data) if mime == "application/json" else data

    def test_context_is_optional_and_counted_toward_quota(self):
        size = len(self.crop) + len(self.context)
        with self.assertRaisesRegex(ValueError, "storage limit"):
            self.store.crops.add(self.crop, self.provenance, size - 1, 0, context=self.context)
        self.assertEqual(self.get("/api/crops"), [])
        key, _ = self.store.crops.add(self.crop, self.provenance, size, 0, context=self.context)
        url = "/api/crops/" + key
        self.assertTrue(self.get(url)["has_context"])
        self.assertEqual(self.get(url + "/context"), self.context)
        self.assertEqual(self.get("/api/dataset")["used_bytes"], size)
        self.assertFalse(self.store.crops.add(self.crop, self.provenance, size, 0)[1])
        self.assertEqual(self.get(url + "/context"), self.context)

    def test_only_recorded_reviews_count_and_filters_intersect(self):
        key, _ = self.store.crops.add(self.crop, self.provenance, 10000, 0)
        fake, _ = self.store.crops.add(self.context, self.provenance | {"source": "synthetic"}, 10000, 0)
        self.store.crops.edit(fake, "Nova", 0, "2026-10-08T00:00:00Z")
        self.store.crops.edit(key, "Defer", 0, "2026-10-08T00:00:00Z")
        before = self.get("/api/dataset")
        self.assertEqual((before["pending"], before["synthetic"], before["recorded"]), (1, 1, 1))
        self.assertEqual(before["goats"]["Nova"]["verified"], 0)
        self.store.crops.edit(key, "Nova", 1, "2026-10-08T00:01:00Z")
        after = self.get("/api/dataset")
        self.assertEqual(after["pending"], 0)
        self.assertEqual(after["goats"]["Nova"]["verified"], 1)
        self.assertNotIn("side", after["goats"]["Nova"]["missing_conditions"])
        filters = "/api/crops?source=approved-recording&identity=Nova&score=high"
        self.assertEqual(self.get(filters + "&status=pending"), [])
        self.assertEqual([item["id"] for item in self.get(filters + "&status=reviewed")], [key])
        self.assertEqual(self.get("/api/crops?score=low"), [])
        item = self.get("/api/crops/" + key)
        self.assertFalse(item["has_context"])
        self.assertEqual([entry["label"] for entry in item["history"]], ["Nova", "Defer"])
        self.assertEqual(dispatch(self.store, "GET", "/api/crops?identity=Invalid")[0], 400)
