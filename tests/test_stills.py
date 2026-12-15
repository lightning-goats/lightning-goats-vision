from datetime import UTC, datetime, timedelta
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import tempfile
from unittest import TestCase, skipUnless

from dashboard import Store, dispatch
from snapshot_archive import image_lock, MAX_PREVIEW, review_image


@skipUnless(find_spec("PIL"), "Install Pillow to test camera still review")
class StillArchiveTest(TestCase):
    def setUp(self):
        from PIL import Image
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Store(self.root / "db.sqlite3", {"reserve_bytes": 1024})
        self.folder = self.root / "recordings" / "instar"
        self.folder.mkdir(parents=True)
        data = BytesIO()
        Image.new("RGB", (800, 450), "green").save(data, "JPEG")
        self.data = data.getvalue()
        self.now = datetime.now(UTC)
        self.path = self.frame(self.now)
        self.route = "/api/stills/" + self.path.name
        self.selection = {"box": [500, 1000, 5500, 6000], "conditions": ["side", "group"]}

    def frame(self, instant):
        stamp = instant.strftime("%Y%m%dT%H%M%S%fZ")
        path = self.folder / f"instar-{stamp}-13-{sha256(self.data).hexdigest()}.jpg"
        path.write_bytes(self.data)
        return path

    def post(self, body):
        code, _, raw = dispatch(self.store, "POST", self.route, json.dumps(body).encode())
        return code, json.loads(raw)

    def test_original_box_scale_context_and_duplicate_after_label(self):
        code, mime, preview = dispatch(self.store, "GET", self.route)
        self.assertEqual((code, mime), (200, "image/jpeg"))
        self.assertLessEqual(len(preview), MAX_PREVIEW)
        code, saved = self.post(self.selection)
        self.assertEqual(code, 200)
        self.assertTrue(saved["added"])
        item = self.store.crops.review(saved["id"])
        self.assertIsNone(item["label"])
        self.assertTrue(item["has_context"])
        self.assertEqual(item["provenance"]["box"], [40, 45, 440, 270])
        self.assertEqual(item["provenance"]["context_box"], [0, 0, 680, 405])
        self.assertEqual(item["provenance"]["conditions"], ["side", "group"])
        self.assertEqual(item["provenance"]["session"], sha256(self.data).hexdigest())
        self.store.crops.edit(saved["id"], "Newton", 0, self.now.isoformat())
        code, same = self.post({"box": [525, 1010, 5500, 6000]})
        self.assertEqual(same, {"id": saved["id"], "added": False})
        self.path.unlink()
        self.assertEqual(self.post(self.selection)[0], 404)
        self.assertEqual(self.store.crops.review(saved["id"])["label"], "Newton")
        self.assertIsNotNone(self.store.crops.image(saved["id"], context=True))
        self.assertEqual(len(self.store.crops.page()), 1)

    def test_visual_proposal_is_expirable_and_has_no_identity(self):
        result = review_image(self.store, self.path.name, self.selection, proposed=True)
        entry = self.store.crops.review(result["id"])
        self.assertIsNone(entry["label"])
        self.assertEqual(entry["provenance"]["origin"], "instar-snapshot")
        self.assertEqual(entry["provenance"]["proposal"], "visual inspection")
        self.assertIn("queued_utc", entry["provenance"])
        self.assertFalse(self.store.crops.export()["samples"])
        self.assertEqual(self.post(self.selection)[1], {"id": result["id"], "added": False})

    def test_rejects_bad_selections_and_limited_storage(self):
        for bad in (None, {}, {"box": [1, 2, 3, 4]}, {"box": [50, False, 1000, 1000]},
                    {"box": [900, 0, 100, 1000]}, {"box": [0, 1, 9500, 10001]},
                    self.selection | {"conditions": ["identity"]}, self.selection | {"label": "Cosmo"}):
            self.assertEqual(self.post(bad)[0], 400)
        self.store.config["crop_quota_bytes"] = 8
        self.assertEqual(self.post(self.selection)[0], 400)
        with image_lock:
            self.assertEqual(self.post(self.selection)[0], 503)
        self.assertFalse(self.store.crops.page())

    def test_expiry_changed_sources_and_paging(self):
        old = self.frame(self.now - timedelta(days=8))
        for i in range(1, 25):
            self.frame(self.now - timedelta(minutes=i))
        result = json.loads(dispatch(self.store, "GET", "/api/stills")[2])
        self.assertEqual(len(result["items"]), 24)
        self.assertTrue(result["more"])
        self.assertEqual(result["items"][0]["id"], self.path.name)
        page = json.loads(dispatch(self.store, "GET", "/api/stills?offset=24")[2])
        self.assertEqual(len(page["items"]), 1)
        self.assertFalse(page["more"])
        for name in (old.name, "../config.json", "latest-preview.jpg"):
            self.assertEqual(dispatch(self.store, "GET", "/api/stills/" + name)[0], 404)
        self.path.write_bytes(b"changed")
        self.assertEqual(self.post(self.selection)[0], 404)
        self.path.unlink()
        self.path.symlink_to(old)
        self.assertEqual(self.post(self.selection)[0], 404)
        self.assertFalse(self.store.crops.page())

    def test_scene_empty_complete_conflict_and_withdraw(self):
        self.route += "/scene"
        self.assertEqual(json.loads(dispatch(self.store, "GET", self.route)[2])["state"], "unreviewed")
        edit = {"revision": 0, "state": "complete", "boxes": [self.selection["box"]]}
        for invalid in (None, {**edit, "boxes": []}, {**edit, "state": "empty"},
                        {**edit, "boxes": edit["boxes"]*2}, {**edit, "revision": False},
                        {**edit, "boxes": [[10, 10, 11, 11]]}):
            self.assertEqual(self.post(invalid)[0], 400)
        code, result = self.post(edit)
        self.assertEqual(code, 200)
        self.assertEqual(result["targets"], [[40, 45, 440, 270]])
        self.assertEqual(self.post(edit)[0], 409)
        self.assertEqual(json.loads(dispatch(self.store, "GET", self.route)[2]), result)
        for revision, state in enumerate(("empty", "unreviewed"), 1):
            code, result = self.post({"revision": revision, "state": state, "boxes": []})
            self.assertEqual(code, 200)
            self.assertEqual(result["revision"], revision+1)
            self.assertEqual(result["state"], state)
        self.assertFalse(self.store.crops.page())
        self.path.write_bytes(b"modified")
        self.assertEqual(dispatch(self.store, "GET", self.route)[0], 404)
        self.route = "/api/stills/" + self.frame(self.now-timedelta(days=8)).name + "/scene"
        self.assertEqual(self.post(edit)[0], 404)

    def test_draft_requires_both_training_roles_and_explicit_save(self):
        from PIL import Image
        from zoneinfo import ZoneInfo
        buf = BytesIO()
        Image.new("RGB", (1280,720), "green").save(buf,"JPEG")
        self.data = buf.getvalue()
        self.path = self.frame(self.now)
        self.route = "/api/stills/" + self.path.name + "/scene"
        session = sha256(self.data).hexdigest()
        day = self.now.astimezone(ZoneInfo("America/Denver")).date().isoformat()
        draft = [{"source":session, "state":"complete", "targets":[[128,72,640,360]]}]
        (self.root/"scene-drafts.json").write_text(json.dumps(draft))
        def get():
            return json.loads(dispatch(self.store, "GET", self.route)[2])
        self.assertNotIn("draft", get())
        with self.store.connect() as db:
            db.execute("CREATE TABLE dataset_roles(kind,identifier,split)")
            db.execute("INSERT INTO dataset_roles VALUES ('session',?,'train')",(session,))
            db.execute("INSERT INTO dataset_roles VALUES ('day',?,'holdout')",(day,))
        self.assertNotIn("draft", get())
        with self.store.connect() as db:
            db.execute("UPDATE dataset_roles SET split='train' WHERE kind='day'")
        result = get()
        self.assertEqual(result["state"], "unreviewed")
        self.assertEqual(result["draft"], [[1000,1000,5000,5000]])
        self.assertFalse(self.store.crops.page())
        edit = {"revision":0, "state":"complete", "boxes":result["draft"], "assisted":True}
        self.assertEqual(self.post(edit)[0], 200)
        self.assertTrue(get()["assisted"])
        self.assertNotIn("draft", get())
        self.assertEqual(self.post(edit)[0], 409)
        self.assertTrue(self.post({**edit,"revision":1,"assisted":False})[1]["assisted"])
