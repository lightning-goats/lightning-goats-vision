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

    def review(self, split, color, boxes, instant=None):
        from PIL import Image
        instant = instant or datetime.now(UTC) - timedelta(days=len(self.days))
        day = instant.astimezone(ZoneInfo("America/Denver")).date().isoformat()
        self.days[day] = split
        out = BytesIO()
        Image.new("RGB", (200,100), color).save(out,"JPEG")
        raw = out.getvalue()
        path = self.folder / f"instar-{instant:%Y%m%dT%H%M%S%fZ}-13-{sha256(raw).hexdigest()}.jpg"
        path.write_bytes(raw)
        scene(self.store, path.name, {"state": "complete" if boxes else "empty", "boxes": boxes, "revision": 0})
        return path

    def test_training_selection_revalidates_omitted_reviews_and_preserves_negatives(self):
        from scene_diversity import plan, training_examples
        start = (datetime.now(ZoneInfo("America/Denver")) - timedelta(days=1)).replace(hour=12)
        start = start.astimezone(UTC)
        box = [[0,2500,10000,7500]]
        files = [self.review("train",(level,level,level),box if i < 4 else [],
                             start + timedelta(minutes=i*10))
                 for i,level in enumerate([5,15,26,200,204,208])]
        self.review("validation","yellow",[],start-timedelta(days=1)).write_bytes(b"invalid")
        data = export(self.store,self.days)
        result = plan(self.store,data)
        self.assertEqual(result["summary"]["kept"],5)
        self.assertEqual(result["summary"]["empty"],2)
        self.assertEqual(result["excluded"][0]["reference"],sha256(files[0].read_bytes()).hexdigest())
        self.assertCountEqual([raw for raw,_ in training_examples(self.store,data,result)],
                              [p.read_bytes() for i,p in enumerate(files) if i != 1])
        self.assertEqual(len(list(examples(self.store,data,"train"))),6)
        with self.assertRaisesRegex(ValueError,"modified"):
            list(training_examples(self.store,data,plan(self.store,data,25)))
        scene(self.store, files[1].name, {"state":"unreviewed","boxes":[],"revision":1})
        with self.assertRaisesRegex(ValueError,"changed"):
            list(training_examples(self.store,data,result))

    def test_scene_pairing_requires_distinct_matches_and_each_region_must_pass(self):
        from scene_diversity import compare
        from PIL import Image
        a,b = (0,0,.5,.5), (.5,.5,1,1)
        frame = Image.new("RGB",(100,100))
        for previous in ([a], [a,a], [a,(0,0,.51,.51)]):
            self.assertIsNone(compare([a,b],frame,previous,frame))
        self.assertIsNone(compare([a,a],frame,[a,b],frame))
        self.assertEqual(compare([a,b],frame,[b,a],frame),0)
        changed = frame.copy()
        changed.paste((120,120,120),(50,50,100,100))
        self.assertEqual(compare([a,b],frame,[b,a],changed),120)

    def test_identical_view_beyond_window_or_different_channel_is_retained(self):
        from scene_diversity import plan
        start = datetime.now(UTC)
        rows = [(start+timedelta(minutes=m),("day",channel,[100,100]),str(i),[(0,0,1,1)],None)
                for i,(m,channel) in enumerate([(0,13),(1,12),(31,13)])]
        with patch("scene_diversity.views",return_value=rows), patch("scene_diversity.compare") as compare:
            self.assertEqual(plan(None,{"version":"a"})["sessions"],["0","1","2"])
            compare.assert_not_called()

    def test_support_uses_only_retained_frozen_roles_and_latest_reviews(self):
        from dashboard import dispatch
        a = self.review("train", "red", [[0,0,5000,5000]])
        b = self.review("validation", "green", [])
        self.review("holdout", "blue", [[0,0,5000,5000]])
        days = self.root/"recording-days.json"
        days.write_text(json.dumps(self.days))
        def counts():
            status, _, body = dispatch(self.store, "GET", "/api/detector-support")
            self.assertEqual(status, 200)
            return json.loads(body)
        blank = dict(frames=0, days=0, targets=0, empty=0, unavailable=0, omissions=0)
        self.assertEqual(counts(), dict(train=blank, validation=blank))
        snapshot(self.store, self.days)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("read pixels")):
            self.assertEqual(counts(), dict(train=blank | dict(frames=1, days=1, targets=1),
                                           validation=blank | dict(frames=1, days=1, empty=1)))
        scene(self.store, a.name, dict(state="unreviewed", boxes=[], revision=1))
        b.unlink()
        self.assertEqual(counts(), dict(train=blank, validation=blank | dict(unavailable=1)))
        days.write_text("{}")
        self.assertEqual(dispatch(self.store, "GET", "/api/detector-support")[0], 503)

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

    def test_reviewed_expiry_is_opt_in_capped_and_rechecked_by_reader(self):
        import os
        import time
        from instar import cleanup, remaining_space
        from scene_retention import inventory, REVIEW_BYTES
        from snapshot_archive import listing
        instant = datetime.now(UTC)-timedelta(days=6)
        a = self.review("train","green",[],instant)
        b = self.review("train","red",[[0,0,10000,10000]],instant+timedelta(seconds=1))
        c = self.review("train","blue",[],instant+timedelta(seconds=2))
        scene(self.store,c.name,{"state":"unreviewed","revision":1,"boxes":[]})
        for path in (a,b,c):
            os.utime(path,(instant.timestamp(),instant.timestamp()))
        original = export(self.store,self.days)
        keep, counts = inventory(self.folder,self.store.path,7)
        self.assertFalse(keep)
        self.assertEqual((counts["reviewed_count"],counts["reviewed_soon"]),(2,2))
        policy = self.root/"scene-retention.json"
        policy.write_text(json.dumps({"reviewed_days":30,"reviewed_bytes":REVIEW_BYTES}))
        with patch("scene_retention.REVIEW_BYTES",b.stat().st_size), patch("scene_retention.enabled",return_value=True):
            selected, counts = inventory(self.folder,self.store.path,7)
            self.assertEqual(selected,{b.name})
            self.assertEqual(counts["reviewed_overflow"],1)
        now = time.time()
        with patch("time.time",return_value=now+2*86400):
            protected = set()
            report = cleanup(self.folder,{},self.store.path,keep=protected)
            self.assertEqual((report["expired_snapshots"],report["extended_count"]),(1,2))
            self.assertFalse(c.exists())
            self.assertFalse(listing(self.root,0)["items"])
            size = a.stat().st_size + b.stat().st_size
            self.assertEqual(remaining_space(self.folder,{"snapshot_quota_bytes":size,"reserve_bytes":1},keep=protected),0)
            self.assertEqual(export(self.store,self.days),original)
            self.assertEqual(len(list(examples(self.store,original,"train"))),2)
            policy.unlink()
            with self.assertRaisesRegex(ValueError,"expired"):
                list(examples(self.store,original,"train"))
            self.assertEqual(snapshot(self.store,self.days)["unavailable"],2)
            policy.write_text(json.dumps({"reviewed_days":30,"reviewed_bytes":REVIEW_BYTES}))
        with patch("time.time",return_value=now+25*86400):
            with self.assertRaisesRegex(ValueError,"expired"):
                list(examples(self.store,original,"train"))
            self.assertEqual(cleanup(self.folder,{},self.store.path)["expired_snapshots"],2)
            self.assertEqual(snapshot(self.store,self.days)["unavailable"],2)

    def test_cap_displaces_recent_original_only_and_retains_review(self):
        from instar import cleanup
        from snapshot_archive import review_image
        instant = datetime.now(UTC)-timedelta(minutes=5)
        older = self.review("train","green",[[0,0,10000,10000]],instant)
        key = review_image(self.store,older.name,{"box":[0,0,9000,9000]})["id"]
        self.store.crops.edit(key,"Nova",0,instant.isoformat())
        image = self.store.crops.image(key)
        self.assertTrue(image)
        newer = self.review("train","red",[],instant+timedelta(seconds=1))
        data = export(self.store,self.days)
        cap = newer.stat().st_size
        (self.root/"scene-retention.json").write_text(json.dumps({"reviewed_days":30,"reviewed_bytes":cap}))
        with patch("scene_retention.REVIEW_BYTES",cap):
            self.assertEqual(snapshot(self.store,self.days)["unavailable"],1)
            with self.assertRaisesRegex(ValueError,"outside reviewed budget"):
                list(examples(self.store,data,"train"))
            report = cleanup(self.folder,{},self.store.path)
            self.assertEqual((report["reviewed_overflow"],report["expired_snapshots"]),(1,1))
            self.assertEqual(report["reviewed_bytes"],cap)
            self.assertEqual(report["used_bytes"],cap)
            self.assertFalse(older.exists())
            self.assertTrue(newer.exists())
            self.assertEqual(snapshot(self.store,self.days)["unavailable"],1)
            self.assertEqual(self.store.crops.review(key)["label"],"Nova")
            self.assertEqual(self.store.crops.image(key),image)
            self.assertEqual(cleanup(self.folder,{},self.store.path)["expired_snapshots"],0)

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

    def test_named_animal_outside_saved_boxes_blocks_detector_job(self):
        from detector_dataset import check_annotations
        from snapshot_archive import review_image
        from training_jobs import Jobs
        path = self.review("train","red",[[0,0,3000,3000]])
        self.review("validation","green",[[0,0,3000,3000]])
        key = review_image(self.store,path.name,dict(box=[6000,6000,9000,9000]))["id"]
        check_annotations(self.store,snapshot(self.store,self.days))
        self.store.crops.edit(key,"Nova",0,"2026-01-01T00:00:00Z")
        from detector_dataset import scene_support
        (self.root/"recording-days.json").write_text(json.dumps(self.days))
        self.assertEqual(scene_support(self.store)["train"]["omissions"], 1)
        with self.assertRaisesRegex(ValueError,"outside reviewed boxes"):
            Jobs(self.store).enqueue_detector(self.days)
        scene(self.store,path.name,dict(state="complete",revision=1,
              boxes=[[0,0,3000,3000],[6000,6000,9000,9000]]))
        check_annotations(self.store,snapshot(self.store,self.days))

        self.assertEqual(scene_support(self.store)["train"]["omissions"], 0)

    def test_detector_job_eligibility_obs_and_stale_reviews(self):
        from training_jobs import Jobs
        jobs = Jobs(self.store)
        box = [[0,0,10000,10000]]
        train = self.review("train","red",box)
        self.review("validation","green",[])
        self.review("holdout","blue",box).write_bytes(b"reserved")
        with self.assertRaisesRegex(ValueError,"validation"):
            jobs.enqueue_detector(self.days)
        self.review("validation","yellow",box)
        key = jobs.enqueue_detector(self.days)
        frozen = json.loads((jobs.root/"inputs"/(key+".json")).read_text())
        self.assertEqual([s["split"] for s in frozen["samples"]].count("holdout"),0)
        with patch("training_jobs.obs_running",return_value=True):
            self.assertEqual(jobs.execute(key,"fixture"),"deferred")
        self.assertEqual(jobs.control(key,"pause"),"paused")
        self.assertEqual(jobs.control(key,"resume"),"queued")
        scene(self.store,train.name,dict(state="unreviewed",revision=1,boxes=[]))
        with patch("training_jobs.obs_running",return_value=False), patch("training_jobs.collection_allowed",return_value=True):
            with self.assertRaisesRegex(ValueError,"changed"):
                jobs.execute(key,"fixture")
        self.assertEqual(jobs.get(key)["state"],"failed")
        self.assertFalse((jobs.root/"results"/(key+".json")).exists())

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
