from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from dashboard import Store

available = all(find_spec(name) for name in ("PIL", "numpy", "onnxruntime"))


@unittest.skipUnless(available, "Install detector.lock for camera sample intake tests")
class IntakeTest(unittest.TestCase):
    def test_import_idempotent_and_queued_as_unlabelled(self):
        from PIL import Image
        from detection import Proposal
        from snapshot_review import pending, process

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            store = Store(folder / "review.db", {"reserve_bytes": 1024})
            encoded = BytesIO()
            Image.new("RGB", (320, 180), "olive").save(encoded, "JPEG")
            raw = encoded.getvalue()
            path = folder / f"instar-20260101T100000000000Z-13-{sha256(raw).hexdigest()}.jpg"
            path.write_bytes(raw)
            model = Mock(category="animal", checksum="test", backend="cuda", trace={"nodes": {}})
            model.detect.return_value = [Proposal((15, 10, 145, 115), .86)]
            self.assertEqual(pending(store, folder, 11), [])
            self.assertEqual(pending(store, folder, 13), [path])
            saved = process(store, path, model, threshold=.4)
            self.assertEqual(saved["inserted"], 1)
            self.assertEqual(pending(store, folder, 13), [])
            item, = store.crops.page(status="pending")
            self.assertIsNone(item["label"])
            self.assertEqual(item["provenance"]["channel"], 13)
            self.assertEqual(item["provenance"]["backend"], "cuda")
            self.assertIsNotNone(store.crops.image(item["id"], context=True))
            store.crops.edit(item["id"], "Unknown", 0, "2026-01-01T13:00:00Z")
            self.assertEqual(process(store, path, model, threshold=.4)["inserted"], 0)
            self.assertEqual(store.crops.review(item["id"])["label"], "Unknown")
            path.write_bytes(b"incorrect source")
            with self.assertRaisesRegex(ValueError, "digest"):
                process(store, path, model, threshold=.4)
