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

    def add_track(self):
        return [self.store.crops.add(
            png((i, 30, 90)), self.provenance | {"captured_utc": f"2025-01-01T12:00:0{i}Z"},
            10000, 0)[0] for i in (1, 2, 3)]

    def change(self, key, action, segment, label=None):
        request = {"action": action, "version": segment["version"], "label": label}
        code, _, result = dispatch(self.store, "POST", f"/api/crops/{key}/segment",
                                   json.dumps(request).encode())
        return code, json.loads(result)

    def test_segment_edits_reject_stale_labels_and_undo_every_member(self):
        first, middle, last = self.add_track()
        initial = self.get(f"/api/crops/{middle}/segment")
        self.assertEqual([row["id"] for row in initial["members"]], [first, middle, last])
        self.store.crops.edit(last, "Newton", 0, "2026-10-01T01:00:00Z")
        status, current = self.change(middle, "label", initial, "Rowan")
        self.assertEqual(status, 409)
        self.assertEqual([row["revision"] for row in current["members"]], [0, 0, 1])
        status, saved = self.change(middle, "label", current, "Newton")
        self.assertEqual(status, 200)
        self.assertTrue(saved["can_undo"])
        self.assertEqual([row["label"] for row in saved["members"]], ["Newton"] * 3)
        self.store = Store(self.store.path)
        status, restored = self.change(first, "undo", saved)
        self.assertEqual(status, 200)
        self.assertEqual([row["label"] for row in restored["members"]], [None, None, "Newton"])

    def test_split_mixed_track_before_bulk_label(self):
        first, middle, last = self.add_track()
        for key, label in [(first, "Cosmo"), (middle, "Nova")]:
            self.store.crops.edit(key, label, 0, "2026-10-01T01:00:00Z")
        mixed = self.store.crops.segment(first)
        self.assertTrue(mixed["mixed"])
        self.assertEqual(self.change(first, "label", mixed, "Nova")[0], 400)
        status, split = self.change(middle, "split", mixed)
        self.assertEqual(status, 200)
        self.assertEqual([row["id"] for row in split["members"]], [middle, last])
        self.assertEqual(self.change(middle, "label", mixed, "Nova")[0], 409)
        self.assertEqual(self.change(middle, "label", split, "Nova")[0], 200)
        self.assertEqual(self.store.crops.review(first)["label"], "Cosmo")
        self.assertEqual(self.store.crops.review(last)["label"], "Nova")

    def test_paired_manual_and_automatic_review_is_counted_once(self):
        manual = self.provenance | {"origin":"instar-manual","box":[0,0,120,120],"frame_size":[400,300]}
        automatic = manual | {"origin":"instar-snapshot","box":[10,10,110,110]}
        auto_id, _ = self.store.crops.add(self.crop,automatic,10000,0)
        manual_id, _ = self.store.crops.add(self.context,manual,10000,0)
        for key in (auto_id,manual_id):
            self.store.crops.edit(key,"Nova",0,"2026-12-10T00:00:00Z")
        summary = self.get("/api/dataset")
        self.assertEqual((summary["duplicates"],summary["held"],summary["goats"]["Nova"]["verified"]), (1,0,1))
        samples = {s["id"]:s for s in self.store.crops.export()["samples"]}
        self.assertTrue(samples[manual_id]["training_eligible"])
        self.assertEqual(samples[auto_id]["duplicate_of"],manual_id)
        self.assertFalse(samples[auto_id]["training_eligible"])
        self.store.crops.edit(auto_id,"Newton",1,"2026-12-10T00:01:00Z")
        self.assertEqual(self.get("/api/dataset")["held"],2)
        self.assertFalse(any(s["training_eligible"] for s in self.store.crops.export()["samples"]))
        self.store.crops.edit(auto_id,None,2,"2026-12-10T00:02:00Z",undo=True)
        self.assertEqual(self.get("/api/dataset")["duplicates"],1)
        self.assertEqual(self.store.crops.review(manual_id)["revision"],1)

    def test_nearby_animals_and_three_claims_stay_held(self):
        from crop_queue import review_groups
        manual = self.provenance | {"origin":"instar-manual","box":[0,0,120,120],"frame_size":[400,300]}
        auto = manual | {"origin":"instar-snapshot","box":[10,10,110,110]}
        for boxes in [[manual,auto | {"box":[25,0,145,120]}], [manual,auto,auto], [manual,manual],
                      [manual,auto | {"proposal":"visual inspection"}]]:
            samples = [{"provenance":p,"id":i,"label":"Nova"} for i,p in enumerate(boxes)]
            conflicts,duplicates = review_groups(samples,["Nova"])
            self.assertFalse(duplicates)
            self.assertEqual(len(conflicts[0]["ids"]),len(boxes))

    def test_saved_scene_repeated_manual_label_requires_current_exact_unambiguous_box(self):
        manual = self.provenance | dict(origin="instar-manual",box=[10,10,99,99],channel=13,frame_size=[400,300])
        exact = manual | dict(box=[5,5,105,105],scene_number=1,scene_revision=1)
        free,_ = self.store.crops.add(self.crop,manual,10000,0)
        saved,_ = self.store.crops.add(self.context,exact,10000,0)
        for key in (free,saved):
            self.store.crops.edit(key,"Nova",0,"2026-12-10T00:00:00Z")
        self.assertEqual(self.get("/api/dataset")["held"],2)
        record = dict(kind="operator scene review",state="complete",revision=1,source=manual["session"],
                      received=manual["captured_utc"],frame_size=manual["frame_size"],targets=[exact["box"]])
        with self.store.connect() as db:
            db.execute("CREATE TABLE scene_reviews(session, revision, record)")
            db.execute("INSERT INTO scene_reviews VALUES (?,1,?)",(manual["session"],json.dumps(record)))
        result = self.get("/api/dataset")
        self.assertEqual((result["held"],result["duplicates"]),(0,1))
        rows = {r["id"]:r for r in self.store.crops.export()["samples"]}
        self.assertEqual(rows[free]["duplicate_of"],saved)
        self.assertTrue(rows[saved]["training_eligible"])
        self.store.crops.edit(free,"Newton",1,"2026-12-10T00:01:00Z")
        self.assertEqual(self.get("/api/dataset")["held"],2)
        self.store.crops.edit(free,None,2,"2026-12-10T00:02:00Z",undo=True)
        for change in [dict(targets=[exact["box"],[30,30,80,80]]),dict(revision=2),dict(state="unreviewed")]:
            with self.store.connect() as db:
                db.execute("UPDATE scene_reviews SET record=?",(json.dumps(record|change),))
            self.assertEqual(self.get("/api/dataset")["held"],2)

    def test_confirm_duplicate_preserves_reviews_and_rejects_stale_decision(self):
        meta = self.provenance | dict(origin="instar-snapshot",timestamp_basis="received",
                                      channel=13,frame_size=[400,300])
        def add(image,box):
            key,_ = self.store.crops.add(image,meta | dict(box=box),100000,0)
            self.store.crops.edit(key,"Nova",0,"2026-01-01T00:00:00Z")
            return key
        def submit(pair,chosen):
            data = dict(ids=pair["ids"],version=pair["version"],chosen=chosen)
            return dispatch(self.store,"POST","/api/duplicate",json.dumps(data).encode())[0]
        a = add(self.crop,[0,0,100,100])
        b = add(self.context,[0,0,50,100])
        pair, = self.get("/api/dataset")["conflicts"]
        self.assertEqual(submit(pair,"foreign"),400)
        self.assertEqual(submit(pair,a),200)
        self.assertEqual(submit(pair,b),409)
        self.store = Store(self.store.path)
        current = self.get("/api/dataset")
        self.assertEqual((current["held"],current["duplicates"],current["goats"]["Nova"]["verified"]),(0,1,1))
        saved, = current["confirmed_pairs"]
        for key in (a,b):
            crop = self.store.crops.review(key)
            self.assertEqual(crop["confirmed_pair"]["chosen"],a)
            self.assertEqual((crop["label"],crop["revision"]),("Nova",1))
        samples = {s["id"]:s for s in self.store.crops.export()["samples"]}
        self.assertEqual(samples[b]["duplicate_of"],a)
        self.assertTrue(samples[a]["training_eligible"])
        self.assertFalse(samples[b]["training_eligible"])
        from reviewed_dataset import backup, snapshot
        self.store.config["reserve_bytes"] = 0
        frozen = snapshot(self.store,{"2025-01-01":"train"},"America/Denver")
        path = backup(self.store,frozen)
        self.assertEqual(submit(saved,None),200)
        with self.assertRaisesRegex(ValueError,"membership differs"):
            backup(self.store,frozen)
        self.assertEqual(Store(path).crops.review(b)["confirmed_pair"]["chosen"],a)
        self.assertEqual(submit(pair,b),409)
        current = self.get("/api/dataset")
        self.assertEqual(current["held"],2)
        self.assertEqual(submit(current["conflicts"][0],b),200)
        self.store.crops.edit(a,"Nova",1,"2026-01-01T00:00:00Z")
        self.assertEqual(self.get("/api/dataset")["held"],2)
        self.assertEqual(submit(saved,None),409)
        latest = self.get("/api/dataset")["conflicts"][0]
        add(png((45,67,89)),[20,30,130,140])
        self.assertEqual(submit(latest,b),409)
        triple, = self.get("/api/dataset")["conflicts"]
        self.assertNotIn("version",triple)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM duplicate_events").fetchone()[0],3)
