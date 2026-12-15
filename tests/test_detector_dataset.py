from datetime import datetime, UTC, timedelta
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import tempfile
from unittest import TestCase, skipUnless
from unittest.mock import patch
from zoneinfo import ZoneInfo

from dashboard import Store
from detector_dataset import examples, export, labels, snapshot
from snapshot_archive import scene


class Rectangles(TestCase):
    def test_normalized_rectangles(self):
        self.assertEqual(labels([[0, 25, 200, 75]], [200,100]), [[0,.5,.5,1,.5]])
        self.assertEqual(labels([], [200,100]), [])
        for rect in [[1,1,1,20], [0,0,500,20], [False,2,18,24]]:
            with self.assertRaises(ValueError):
                labels([rect], [200,100])


@skipUnless(find_spec("PIL"), "Pillow required")
class DetectorDatasetTest(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.store = Store(self.root/"db", {"reserve_bytes": 10})
        self.folder = self.root/"recordings/instar"
        self.folder.mkdir(parents=True)
        self.days = {}

    def review(self, split, color, boxes):
        from PIL import Image
        instant = datetime.now(UTC) - timedelta(days=len(self.days))
        day = instant.astimezone(ZoneInfo("America/Denver")).date().isoformat()
        self.days[day] = split
        out = BytesIO()
        Image.new("RGB", (200,100), color).save(out,"JPEG")
        raw = out.getvalue()
        path = self.folder / f"instar-{instant:%Y%m%dT%H%M%S%fZ}-13-{sha256(raw).hexdigest()}.jpg"
        path.write_bytes(raw)
        scene(self.store, path.name, {"state": "complete" if boxes else "empty", "boxes": boxes, "revision": 0})
        return path

    def test_split_empty_retention_and_withdrawal(self):
        a = self.review("train", "red", [[0,2500,10000,7500]])
        b = self.review("validation", "green", [])
        c = self.review("holdout", "blue", [])
        c.write_bytes(b"never read")
        manifest = export(self.store, self.days)
        self.assertEqual(len(manifest["samples"]), 2)
        self.assertEqual(list(examples(self.store, manifest, "train")), [(a.read_bytes(), [[0,.5,.5,1,.5]])])
        self.assertEqual(list(examples(self.store, manifest, "validation")), [(b.read_bytes(), [])])
        with self.assertRaises(ValueError):
            list(examples(self.store, manifest, "holdout"))
        self.assertEqual(export(self.store,self.days), manifest)
        self.assertEqual(len(list(self.root.rglob("*.jpg"))), 3)
        scene(self.store, a.name, {"state": "unreviewed", "boxes": [], "revision": 1})
        with self.assertRaisesRegex(ValueError, "changed"):
            list(examples(self.store, manifest, "train"))
        b.unlink()
        with self.assertRaisesRegex(ValueError, "expired"):
            list(examples(self.store, manifest, "validation"))
        updated = snapshot(self.store, self.days)
        self.assertEqual((updated["unavailable"], updated["samples"]), (1, []))

    def test_freeze_unreviewed_receipts_without_creating_training_examples(self):
        from detector_sweep import check_sample
        with self.store.connect() as db:
            db.execute("CREATE TABLE snapshot_runs(checksum TEXT PRIMARY KEY, report TEXT)")
            for i in range(1,5):
                db.execute("INSERT INTO snapshot_runs VALUES (?, ?)", (str(i), json.dumps({
                    "received": f"2026-12-0{i+1}T03:00:00+00:00","proposals":0})))
        days = {"2026-12-01":"train", "2026-12-02":"validation", "2026-12-03":"holdout"}
        self.assertEqual(snapshot(self.store,days)["samples"], [])
        with self.store.connect() as db:
            check_sample(db,"1",{"source":"1"})
            for key in ("2","3","4"):
                with self.assertRaises(ValueError):
                    check_sample(db,key,{"source":key})
        with self.assertRaisesRegex(ValueError,"must remain"):
            snapshot(self.store,dict.fromkeys(days,"train"))

    def test_integrity_reserve_and_role_conflicts(self):
        a = self.review("train", "red", [])
        initial = export(self.store, self.days)
        with self.assertRaisesRegex(ValueError, "must remain"):
            snapshot(self.store, dict.fromkeys(self.days, "validation"))
        with patch("detector_dataset.shutil.disk_usage") as usage:
            usage.return_value.free = 4096
            with self.assertRaisesRegex(OSError, "reserve"):
                export(self.store, self.days)
        self.assertEqual(json.loads((self.root/"detector-dataset.json").read_text()), initial)
        a.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest"):
            list(examples(self.store, initial, "train"))
        initial["samples"][0]["labels"].append([0,.5,.5,1,1])
        with self.assertRaisesRegex(ValueError, "Manifest changed"):
            list(examples(self.store, initial, "train"))

    def test_training_check_ignores_reserved_bytes_and_counts_empty(self):
        from detector_dataset import verify_training
        a = self.review("train","red",[[0,0,600,1200],[5000,5000,10000,10000]])
        b = self.review("train","yellow",[])
        for split,color in (("validation","green"),("holdout","blue")):
            self.review(split,color,[]).write_bytes(b"not for training")
        data = export(self.store,self.days)
        self.assertEqual(verify_training(self.store,data),
                         dict(version=data["version"],frames=2,days=2,empty=1,targets=2,
                              small=1,larger=1,jpeg_bytes=a.stat().st_size+b.stat().st_size))

    def test_rehashed_manifest_cannot_invent_review_revision_or_duplicate(self):
        from detector_dataset import verify_training
        from recognition import digest
        self.review("train","red",[])
        data = export(self.store,self.days)
        for field,value in [("revision",55),("day","2001-01-01"),("duplicate",True)]:
            changed = json.loads(json.dumps(data))
            if field == "duplicate":
                changed["samples"] *= 2
            else:
                changed["samples"][0][field] = value
            changed["version"] = digest({k:v for k,v in changed.items() if k not in ("version","unavailable")})
            with self.assertRaises(ValueError):
                verify_training(self.store,changed)
