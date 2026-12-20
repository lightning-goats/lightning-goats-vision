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

    def test_assistant_suggestion_never_labels_or_survives_a_review(self):
        from zoneinfo import ZoneInfo
        from reviewed_dataset import ensure_roles, freeze_receipt
        key = review_image(self.store,self.path.name,self.selection,proposed=True)["id"]
        queue = self.store.crops
        before = queue.export()
        with self.assertRaises(ValueError):
            queue.suggest(key,"Nova","White ears")
        zone = ZoneInfo("America/Denver")
        day = self.now.astimezone(zone).date().isoformat()
        with self.store.connect() as db:
            ensure_roles(db)
            freeze_receipt(db,{day:"train"},zone,sha256(self.data).hexdigest(),self.now.isoformat())
        queue.suggest(key,"Nova","White ears")
        self.assertEqual(queue.review(key)["visual_suggestion"]["name"],"Nova")
        self.assertIsNone(queue.review(key)["label"])
        self.assertEqual(queue.export(),before)
        for split in ("validation","holdout"):
            with self.store.connect() as db:
                db.execute("UPDATE dataset_roles SET split=?",(split,))
            self.assertNotIn("visual_suggestion",queue.review(key))
            with self.assertRaises(ValueError):
                queue.suggest(key,"Cosmo","Dark coat")
        with self.store.connect() as db:
            db.execute("UPDATE dataset_roles SET split='train'")
        queue.edit(key,"Rowan",0,self.now.isoformat())
        self.assertNotIn("visual_suggestion",queue.review(key))
        self.assertEqual(queue.export()["samples"][0]["label"],"Rowan")
        with self.assertRaises(ValueError):
            queue.suggest(key,"Nova","White ears")
        queue.edit(key,None,1,self.now.isoformat(),undo=True)
        self.assertNotIn("visual_suggestion",queue.review(key))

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

    def test_review_saved_target_requires_current_revision_and_preserves_history(self):
        selection = {"scene_revision":1,"scene_number":2,"conditions":["partial","resting","mesh"]}
        self.assertEqual(self.post(selection)[0],409)
        for bad in ({"scene_number":True},{"scene_revision":0},{"scene_number":-1},
                    {"scene_number":9},{"box":self.selection["box"]}):
            self.assertEqual(self.post(selection | bad)[0],400)
        def save(edit):
            return dispatch(self.store,"POST",self.route+"/scene",json.dumps(edit).encode())[0]
        boxes = [[0,0,1500,1000],[4000,2000,9500,8000]]
        self.assertEqual(save({"revision":0,"state":"complete","boxes":boxes}),200)
        self.assertFalse(self.store.crops.page())
        code, saved = self.post(selection)
        self.assertEqual(code,200)
        self.assertTrue(saved["added"])
        item = self.store.crops.review(saved["id"])
        self.assertIsNone(item["label"])
        self.assertTrue(item["has_context"])
        meta = item["provenance"]
        self.assertEqual(meta["box"],[320,90,760,360])
        self.assertEqual(meta["conditions"],["partial","resting","mesh"])
        self.assertEqual((meta["scene_revision"],meta["scene_number"],meta["scene_assisted"]),(1,2,False))
        self.store.crops.edit(saved["id"],"Unknown",0,self.now.isoformat())
        self.assertEqual(self.post(selection)[1],{"id":saved["id"],"added":False})
        self.assertEqual(save({"revision":1,"state":"complete","boxes":boxes[::-1]}),200)
        self.assertEqual(self.post(selection)[0],409)
        self.assertEqual(save({"revision":2,"state":"unreviewed","boxes":[]}),200)
        self.assertEqual(self.post(selection | {"scene_revision":3})[0],409)
        self.assertEqual(len(self.store.crops.page()),1)
        self.assertEqual(self.store.crops.review(saved["id"])["label"],"Unknown")
        self.path.unlink()
        self.assertEqual(self.post(selection)[0],404)

    def test_new_training_omission_is_visible_before_reload(self):
        from zoneinfo import ZoneInfo
        from reviewed_dataset import ensure_roles, freeze_receipt
        key = self.post(self.selection)[1]["id"]
        stamp = self.now.isoformat()
        zone = ZoneInfo("America/Denver")
        day = self.now.astimezone(zone).date().isoformat()
        session = sha256(self.data).hexdigest()
        self.route += "/scene"
        self.store.crops.edit(key,"Nova",0,stamp)
        with self.store.connect() as db:
            ensure_roles(db)
            freeze_receipt(db,{day:"train"},zone,session,stamp)
        status, saved = self.post(dict(state="empty",revision=0,boxes=[]))
        self.assertEqual(status,200)
        self.assertEqual(saved,json.loads(dispatch(self.store,"GET",self.route)[2]))
        self.assertEqual(saved["guides"],[dict(id=key,box=[40,45,440,270])])
        _, changed = self.post(dict(state="complete",revision=1,boxes=[[6500,500,9900,9900]]))
        self.assertEqual(changed["guides"],saved["guides"])

    def test_omission_guides_follow_latest_scene_crop_and_roles(self):
        from zoneinfo import ZoneInfo
        from reviewed_dataset import ensure_roles, freeze_receipt
        key = self.post(self.selection)[1]["id"]
        stamp = self.now.isoformat()
        zone = ZoneInfo("America/Denver")
        day = self.now.astimezone(zone).date().isoformat()
        session = sha256(self.data).hexdigest()
        self.route += "/scene"
        self.assertEqual(self.post(dict(state="empty",revision=0,boxes=[]))[0],200)
        self.store.crops.edit(key,"Nova",0,stamp)
        def items():
            return json.loads(dispatch(self.store,"GET","/api/stills?mode=omissions")[2])["items"]
        def read():
            return json.loads(dispatch(self.store,"GET",self.route)[2])
        self.assertFalse(items())
        with self.store.connect() as db:
            ensure_roles(db)
            freeze_receipt(db,{day:"train"},zone,session,stamp)
        self.assertEqual(len(items()),1)
        self.assertEqual(read()["guides"],[dict(id=key,box=[40,45,440,270])])
        self.assertEqual(read()["revision"],1)
        for kind in ("session","day"):
            with self.store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='holdout' WHERE kind=?",(kind,))
            self.assertFalse(items())
            self.assertNotIn("guides",read())
            with self.store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='train'")
        self.store.crops.edit(key,"Defer",1,stamp)
        self.assertFalse(items())
        self.store.crops.edit(key,"Nova",2,stamp)
        self.assertEqual(len(items()),1)
        self.assertEqual(self.post(dict(state="complete",revision=1,boxes=[self.selection["box"]]))[0],200)
        self.assertFalse(items())
        self.assertNotIn("guides",read())
        self.assertEqual(self.store.crops.review(key)["revision"],3)

    def test_error_inspection_requires_review_and_matched_training_receipt(self):
        from zoneinfo import ZoneInfo
        from reviewed_dataset import ensure_roles, freeze_receipt
        session = sha256(self.data).hexdigest()
        zone = ZoneInfo("America/Denver")
        day = self.now.astimezone(zone).date().isoformat()
        stamp = self.now.isoformat()
        self.route += "/scene"
        merged = [0,0,320,180]
        extra = [500,200,600,300]
        report = dict(channel=13,received=stamp,proposals=2,threshold=.4,
                      detections=[dict(box=merged),dict(box=extra)])
        with self.store.connect() as db:
            ensure_roles(db)
            freeze_receipt(db,{day:"train"},zone,session,stamp)
            db.execute("CREATE TABLE snapshot_runs(checksum,report)")
            db.execute("INSERT INTO snapshot_runs VALUES (?,?)",(session,json.dumps(report)))
        def listed():
            return json.loads(dispatch(self.store,"GET","/api/stills?mode=errors")[2])["items"]
        def read():
            return json.loads(dispatch(self.store,"GET",self.route)[2])
        self.assertFalse(listed())
        boxes = [[0,0,2000,4000],[2000,0,4000,4000]]
        _,data = self.post(dict(state="complete",boxes=boxes,revision=0))
        self.assertEqual(data["errors"],dict(missed=[2],merges=[merged],unmatched=[extra],threshold=.4))
        self.assertEqual(read()["errors"],data["errors"])
        self.assertEqual(len(listed()),1)
        for kind in ("session","day"):
            with self.store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='validation' WHERE kind=?",(kind,))
            self.assertFalse(listed())
            self.assertNotIn("errors",read())
            with self.store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='train'")
        for change in (dict(channel=12),dict(received="other"),dict(proposals=3),
                       dict(detections=[dict(box=[0,0,900,450]),dict(box=extra)])):
            with self.store.connect() as db:
                db.execute("UPDATE snapshot_runs SET report=?",(json.dumps(report | change),))
            self.assertFalse(listed())
            self.assertNotIn("errors",read())
        with self.store.connect() as db:
            db.execute("UPDATE snapshot_runs SET report=?",(json.dumps(report),))
            self.assertNotIn("errors",json.loads(db.execute("SELECT record FROM scene_reviews").fetchone()[0]))
        self.assertEqual(self.post(dict(state="empty",boxes=[],revision=1))[1]["errors"]["unmatched"],
                         [merged,extra])
        many = report | dict(proposals=9,detections=[dict(box=[20*i,10,20*i+16,30]) for i in range(9)])
        with self.store.connect() as db:
            db.execute("UPDATE snapshot_runs SET report=?",(json.dumps(many),))
        self.assertEqual(len(read()["errors"]["unmatched"]),9)
        self.assertEqual(len(listed()),1)
        self.assertNotIn("errors",self.post(dict(state="unreviewed",boxes=[],revision=2))[1])
        self.assertFalse(listed())

    def test_hourly_validation_samples_before_filtering_reviewed_receipts(self):
        from unittest.mock import patch
        from zoneinfo import ZoneInfo
        from reviewed_dataset import ensure_roles, freeze_receipt
        from snapshot_archive import scene
        zone = ZoneInfo("America/Denver")
        base = self.now.replace(minute=0,second=0,microsecond=0) - timedelta(hours=4)
        files = []
        self.path.unlink()
        with self.store.connect() as db:
            ensure_roles(db)
            for index, minutes in enumerate((10, 40, 70, 90, 150)):
                instant = base + timedelta(minutes=minutes)
                self.data += bytes([index])
                files.append(self.frame(instant).name)
                day = instant.astimezone(zone).date().isoformat()
                freeze_receipt(db,{day:"validation"},zone,sha256(self.data).hexdigest(),instant.isoformat())
        def rows(offset=0, mode="hourly"):
            code, _, body = dispatch(self.store,"GET",f"/api/stills?mode={mode}&offset={offset}")
            self.assertEqual(code, 200)
            return [item["id"] for item in json.loads(body)["items"]]
        self.assertEqual(rows(), [files[4], files[3], files[1]])
        with patch("snapshot_archive.PAGE_SIZE", 1):
            self.assertEqual(rows(1), [files[3]])
            self.assertEqual(rows(2), [files[1]])
        scene(self.store,files[3],dict(state="empty",boxes=[],revision=0))
        self.assertEqual(rows(), [files[4], files[1]])
        self.assertIn(files[2], rows(mode="validation"))
        scene(self.store,files[3],dict(state="unreviewed",boxes=[],revision=1))
        self.assertEqual(rows(), [files[4], files[3], files[1]])

    def test_validation_needs_both_roles_and_never_requires_detections(self):
        from zoneinfo import ZoneInfo
        from reviewed_dataset import ensure_roles, freeze_receipt
        session = sha256(self.data).hexdigest()
        zone = ZoneInfo("America/Denver")
        day = self.now.astimezone(zone).date().isoformat()
        def items():
            code, _, raw = dispatch(self.store,"GET","/api/stills?mode=validation")
            self.assertEqual(code,200)
            return json.loads(raw)["items"]
        self.assertFalse(items())
        with self.store.connect() as db:
            ensure_roles(db)
            freeze_receipt(db,{day:"validation"},zone,session,self.now.isoformat())
        row, = items()
        self.assertFalse(row["draft"])
        self.assertEqual(row["id"],self.path.name)
        self.route += "/scene"
        self.assertEqual(self.post(dict(state="empty",boxes=[],revision=0))[0],200)
        self.assertFalse(items())
        self.assertEqual(self.post(dict(state="unreviewed",boxes=[],revision=1))[0],200)
        self.assertEqual(len(items()),1)
        for kind in ("day","session"):
            with self.store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='holdout' WHERE kind=?",(kind,))
            self.assertFalse(items())
            with self.store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='validation'")

    def test_misses_only_include_matching_unreviewed_training_receipts(self):
        from zoneinfo import ZoneInfo
        from reviewed_dataset import ensure_roles, freeze_receipt
        session = sha256(self.data).hexdigest()
        zone = ZoneInfo("America/Denver")
        day = self.now.astimezone(zone).date().isoformat()
        received = self.now.isoformat()
        query = "/api/stills?mode=misses"
        def items():
            code, _, raw = dispatch(self.store, "GET", query)
            self.assertEqual(code, 200)
            return json.loads(raw)["items"]
        self.assertFalse(items())
        with self.store.connect() as db:
            ensure_roles(db)
            freeze_receipt(db,{day:"train"},zone,session,received)
            db.execute("CREATE TABLE snapshot_runs(checksum TEXT PRIMARY KEY,report TEXT)")
            db.execute("INSERT INTO snapshot_runs VALUES (?,?)",(session,json.dumps({
                "channel":13, "received":received, "proposals":0})))
        self.frame(self.now + timedelta(seconds=1))
        from unittest.mock import patch
        with patch("snapshot_archive.cutoff",return_value=self.now.timestamp()+10):
            self.assertFalse(items())
        with patch("snapshot_archive.PAGE_SIZE",1):
            self.assertEqual([item["id"] for item in items()],[self.path.name])
        self.route += "/scene"
        self.assertEqual(self.post({"state":"empty","boxes":[],"revision":0})[0],200)
        self.assertFalse(items())
        self.assertEqual(self.post({"state":"unreviewed","boxes":[],"revision":1})[0],200)
        self.assertEqual(len(items()),1)
        for kind in ("session","day"):
            with self.store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='holdout' WHERE kind=?",(kind,))
            self.assertFalse(items())
            with self.store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='train'")
        with self.store.connect() as db:
            db.execute("UPDATE snapshot_runs SET report=json_set(report,'$.proposals',1)")
        self.assertFalse(items())
        self.assertEqual(dispatch(self.store,"GET","/api/stills?mode=typo")[0],400)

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
        def queue():
            return json.loads(dispatch(self.store,"GET","/api/stills?mode=drafts")[2])["items"]
        self.assertEqual(queue(),[])
        self.assertNotIn("draft", get())
        with self.store.connect() as db:
            db.execute("CREATE TABLE dataset_roles(kind,identifier,split)")
            db.execute("INSERT INTO dataset_roles VALUES ('session',?,'train')",(session,))
            db.execute("INSERT INTO dataset_roles VALUES ('day',?,'holdout')",(day,))
        self.assertNotIn("draft", get())
        self.assertEqual(queue(),[])
        with self.store.connect() as db:
            db.execute("UPDATE dataset_roles SET split='train' WHERE kind='day'")
        result = get()
        self.assertEqual(result["state"], "unreviewed")
        self.assertEqual(result["draft"], [[1000,1000,5000,5000]])
        self.assertFalse(self.store.crops.page())
        self.assertEqual([i["id"] for i in queue()],[self.path.name])
        edit = {"revision":0, "state":"complete", "boxes":result["draft"], "assisted":True}
        self.assertEqual(self.post(edit)[0], 200)
        self.assertTrue(get()["assisted"])
        self.assertEqual(queue(),[])
        self.assertNotIn("draft", get())
        self.assertEqual(self.post(edit)[0], 409)
        self.assertTrue(self.post({**edit,"revision":1,"assisted":False})[1]["assisted"])

    def test_staged_outlines_require_current_training_review_and_exact_extent(self):
        from zoneinfo import ZoneInfo
        from reviewed_dataset import ensure_roles, freeze_receipt
        key = self.post(self.selection)[1]["id"]
        other = [800,1100,5200,5800]
        second = self.post(dict(box=other))[1]["id"]
        stamp = self.now.isoformat()
        for crop in (key,second):
            self.store.crops.edit(crop,"Nova",0,stamp)
        zone = ZoneInfo("America/Denver")
        day = self.now.astimezone(zone).date().isoformat()
        with self.store.connect() as db:
            ensure_roles(db)
            freeze_receipt(db,{day:"train"},zone,sha256(self.data).hexdigest(),stamp)
        self.route += "/scene"
        status, scene = self.post(dict(state="empty",revision=0,boxes=[]))
        self.assertEqual(status,200)
        self.assertFalse(scene["guide_revisions"])
        edit = dict(state="complete",revision=1,boxes=[self.selection["box"]],outlines={key:1})
        self.assertEqual(self.post(edit)[0],409)
        with self.store.connect() as db:
            pair, = self.store.crops.frame_choices(db,key)
        code,_ = self.store.crops.choose_duplicate(dict(ids=pair["ids"],version=pair["version"],
                                                       chosen=key),stamp)
        self.assertEqual(code,200)
        current = json.loads(dispatch(self.store,"GET",self.route)[2])
        self.assertEqual(current["guide_revisions"],{key:1})
        self.assertEqual(len(current["guides"]),2)
        self.assertEqual(self.post(edit | dict(boxes=[other],outlines={second:1}))[0],409)
        self.assertEqual(self.post(edit | dict(boxes=[other]))[0],400)

        with self.store.connect() as db:
            db.execute("UPDATE dataset_roles SET split='validation' WHERE kind='day'")
        self.assertEqual(self.post(edit)[0],409)
        with self.store.connect() as db:
            db.execute("UPDATE dataset_roles SET split='train' WHERE kind='day'")
        self.store.crops.edit(key,"Cosmo",1,stamp)
        self.assertEqual(self.post(edit)[0],409)
        self.assertEqual(self.post(edit | dict(boxes=edit["boxes"]+[other],
                                               outlines={key:2,second:1}))[0],400)
        code, saved = self.post(edit | dict(outlines={key:2}))
        self.assertEqual(code,200)
        self.assertTrue(saved["assisted"])
        self.assertEqual(saved["outlines"],{key:2})
        self.assertEqual(saved["revision"],2)
        self.assertNotIn("guides",saved)
        self.assertEqual(self.store.crops.review(key)["revision"],2)
