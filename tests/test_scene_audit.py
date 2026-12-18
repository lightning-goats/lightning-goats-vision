import json
import sqlite3
import unittest

from scene_audit import audit, scores


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE scene_reviews(session, revision, record);
            CREATE TABLE snapshot_runs(checksum, report);
            CREATE TABLE dataset_roles(kind, identifier, split);
            INSERT INTO dataset_roles VALUES ('day','2026-12-15','train');
        """)
        self.box = [10, 10, 30, 30]

    def scene(self, session, boxes, detections, split="train", truncated=False):
        record = {"source": session, "state": "complete" if boxes else "empty",
                  "targets": boxes, "revision": 1, "received": "2026-12-16T03:00:00+00:00"}
        self.db.execute("INSERT INTO scene_reviews VALUES (?,1,?)", (session, json.dumps(record)))
        self.db.execute("INSERT INTO dataset_roles VALUES ('session',?,?)", (session, split))
        report = {"detector": "test-model", "channel": 13, "backend": "cuda", "threshold": .4,
                  "received": record["received"], "proposals": len(detections),
                  "detections": [{"box": b} for b in detections],
                  "comparison": {"extra": [{"box": self.box}], "threshold": .3, "truncated": truncated}}
        self.db.execute("INSERT INTO snapshot_runs VALUES (?,?)",
                        (session, json.dumps(report) if split == "train" else "reserved"))

    def test_latest_revision_and_no_reserved_reports(self):
        self.scene("a", [self.box], [])
        self.scene("b", [], [self.box], truncated=True)
        self.scene("c", [], [], "holdout")
        self.scene("d", [], [], "validation")
        result = audit(self.db)
        self.assertEqual(result["scored"], 2)
        a,b = result["runs"]
        self.assertEqual((a["misses"], a["empty"], a["empty_detections"], a["unmatched"]), (1,1,1,1))
        self.assertEqual((b["frames"], b["hits"], b["paired_baseline"]["hits"]), (1,1,0))
        self.assertNotEqual(a["scenes"], b["scenes"])
        self.db.execute("INSERT INTO scene_reviews VALUES ('a',2,?)",
                        (json.dumps({"source": "a", "state": "unreviewed"}),))
        self.assertEqual(audit(self.db)["scored"], 1)
        self.db.execute("UPDATE dataset_roles SET split='validation' WHERE kind='day'")
        self.assertFalse(audit(self.db)["runs"])

    def test_provisional_records_never_replace_operator_data(self):
        self.scene("a", [], [self.box])
        marked = {"source": "a", "targets": [self.box], "state": "complete"}
        result = audit(self.db, [marked])
        self.assertEqual(result["scope"], "provisional")
        self.assertEqual(result["runs"][0]["hits"], 1)
        self.assertEqual(audit(self.db)["runs"][0]["hits"], 0)
        with self.assertRaises(ValueError):
            audit(self.db, [marked, marked])

    def test_absent_run_is_missing_not_a_detector_miss(self):
        self.scene("a",[self.box],[])
        self.scene("b",[self.box],[],"holdout")
        self.db.execute("DELETE FROM snapshot_runs")
        result = audit(self.db)
        self.assertEqual((result["missing_boxes"],result["scored"]),(1,0))
        self.db.execute("UPDATE dataset_roles SET split='validation' WHERE kind='day'")
        self.assertEqual(audit(self.db)["missing_boxes"],0)

    def test_merge_cannot_credit_both_goats(self):
        row = scores([self.box, [30,10,50,30]], [{"box": [10,10,50,30]}])
        self.assertEqual((row["hits"], row["misses"], row["possible_merges"]), (1,1,1))

    def test_view_inventory_separates_timing_support_and_reserved_days(self):
        from regions import views
        from view_evidence import inventory, suppression_counts
        for key in ("a","b","c","d"):
            self.scene(key,[],[],"holdout" if key=="d" else "train")
            if key=="d":
                continue
            rows = [dict(region=list(r),predictions=[],truncated=key=="c")
                    for r in views(1280,720,tiled=True)]
            times = [1000,20,30,40,50] if key=="a" else [0,30,40,50,60]
            self.db.execute("""UPDATE snapshot_runs SET report=json_set(report,'$.views',json(?),
                '$.forward_ms',json(?)) WHERE checksum=?""",(json.dumps(rows),json.dumps(times),key))
        stats = suppression_counts(self.db)
        self.assertEqual((stats["frames"],stats["rejected"]),(2,1))
        run, = inventory(self.db)
        self.assertEqual((run["frames"],run["timed"],run["rejected"],run["full_blank"]),(2,1,1,2))
        self.assertEqual(run["forward_ms"]["four_tiles"],dict(median=140,p95=140))
        self.assertEqual(run["forward_ms"]["all"]["median"],1140)
        self.db.execute("UPDATE dataset_roles SET split='validation' WHERE kind='day'")
        self.assertEqual(inventory(self.db),[])
        self.assertEqual(suppression_counts(self.db)["frames"],0)

    def test_replay_rejects_mismatches_and_never_pools_views(self):
        from regions import views
        from scene_audit import view_comparison
        pair = [self.box,[30,10,50,30]]
        record = dict(targets=pair,frame_size=[90,90])
        group = dict(box=[10,10,50,30],score=.97)
        rows = [dict(region=list(r),predictions=[],truncated=False) for r in views(90,90,tiled=True)]
        rows[0]["predictions"] = [group]
        rows[1]["predictions"] = [dict(box=b,score=.8) for b in pair]
        report = dict(views=rows,threshold=.4,detections=[group])
        row = view_comparison(record,report)
        self.assertEqual((row["possible"],row["warned_possible"],row["warned"]),(1,1,1))
        self.assertEqual((row["clear_hits"],row["guarded_hits"]),(1,0))
        other = view_comparison(record | dict(targets=[group["box"]]),report)
        self.assertEqual((other["warned_possible"],other["warned"]),(0,1))
        rows[3]["predictions"] = [rows[1]["predictions"].pop()]
        self.assertEqual(view_comparison(record,report)["warned"],0)
        self.assertIsNone(view_comparison(record,report | dict(detections=[])))
        rows[3]["truncated"] = True
        self.assertIsNone(view_comparison(record,report))
        rows[3]["truncated"] = False
        rows[3]["predictions"][0]["box"] = self.box
        self.assertIsNone(view_comparison(record,report))

    def test_same_receipts_for_full_and_tiled_even_when_one_log_is_truncated(self):
        from regions import views
        for key in ("a","b"):
            self.scene(key,[self.box],[self.box])
            rows = [dict(region=list(r),predictions=[],truncated=False) for r in views(90,90,tiled=True)]
            rows[1].update(predictions=[dict(box=self.box,score=.6)],truncated=key=="b")
            self.db.execute("UPDATE scene_reviews SET record=json_set(record,'$.frame_size',json('[90,90]')) WHERE session=?",(key,))
            self.db.execute("""UPDATE snapshot_runs SET report=json_set(report,'$.views',json(?),
                '$.detections[0].score',0.6) WHERE checksum=?""",(json.dumps(rows),key))
        baseline,lower = audit(self.db)["runs"]
        self.assertNotIn("views",lower)
        v = baseline["views"]
        self.assertEqual((v["frames"],v["rejected"],v["full_hits"],v["tiled_hits"],v["gained"]),(1,1,0,1,1))

    def test_tracker_ceiling_matches_fresh_tracker_without_using_truth(self):
        from tracking import Tracker,Detection
        from scene_audit import clear_predictions
        boxes = [self.box,[15,10,35,30],[50,10,70,30]]
        for group in ([],boxes,boxes[:2],boxes[-1:],boxes*3):
            detections = [dict(box=b) for b in group]
            states = Tracker().step("one",0,[Detection(b) for b in group])
            self.assertEqual(clear_predictions(detections),
                             [d for d,m in zip(detections,states) if not m.obstructed])
        row = scores(boxes,[dict(box=b) for b in boxes])
        self.assertEqual((row["clear_hits"],row["blocked_boxes"],row["hits"]),(1,2,3))
        row = scores(boxes,[dict(box=b) for b in boxes*3])
        self.assertEqual((row["clear_hits"],row["blocked_boxes"],row["over_capacity"]),(0,9,1))

    def test_unmatched_prediction_can_block_a_correct_match(self):
        from scene_audit import linked_summary
        record = dict(targets=[self.box],frame_size=[80,80])
        links = {0:("Nova","a",1)}
        extra = [dict(box=self.box),dict(box=[20,10,40,30])]
        row = linked_summary([("v1",links,record,extra)])
        self.assertEqual((row["joint_max"],row["clear_joint_max"]),(1,0))
        self.assertEqual(row["goats"]["Nova"]["clear_eligible"],0)

    def test_overlapping_targets_preserve_assignment_and_separate_background_predictions(self):
        boxes = [self.box,[15,10,35,30],[40,10,60,30]]
        row = scores(boxes,[{"box":self.box},{"box":[30,10,32,15]},{"box":[60,10,70,30]}])
        self.assertEqual((row["overlap_hits"],row["overlap_targets"],row["hits"]),(1,2,1))
        self.assertEqual((row["unmatched"],row["disjoint_predictions"]),(2,1))
        self.assertEqual(scores([], [{"box":self.box}])["disjoint_predictions"],1)

    def test_paired_view_counts_boundary_losses_and_rejects_reserved_days(self):
        from scene_audit import paired_views
        other = [70,10,90,30]
        self.scene("a",[self.box,other],[])
        records = [{"source":"a","state":"complete","targets":[self.box,other]}]
        def report(region,box):
            return {"detector":"md","frames":[{"source":"a","region":region,
                                               "predictions":[{"box":box,"score":.4}]}]}
        full = report([0,0,1280,720],self.box)
        crop = report([40,0,100,50],other)
        result = paired_views(self.db,records,full,crop)["thresholds"]["0.4"]
        self.assertEqual(result["all_gained"],1)
        self.assertEqual(result["all_lost"],1)
        self.assertEqual(result["edge_lost"],1)
        self.assertEqual(result["edge_gained"],0)
        for bad in [crop | {"detector":"other"}, crop | {"frames":crop["frames"]*2},
                    crop | {"frames":[crop["frames"][0] | {"source":"other"}]}]:
            with self.assertRaises(ValueError):
                paired_views(self.db,records,full,bad)
        self.db.execute("UPDATE dataset_roles SET split='holdout' WHERE kind='day'")
        with self.assertRaisesRegex(ValueError,"training day"):
            paired_views(self.db,records,full,crop)

    def test_spatial_summary_preserves_global_matches_and_uses_actual_frame_size(self):
        left, middle = [20,0,30,10], [30,0,40,10]
        self.scene("a",[left,middle],[[20,0,40,10]])
        self.scene("b",[],[])
        records = [{"source":"a","state":"complete","targets":[left,middle,[73,70,80,77]],
                    "frame_size":[90,100]},
                   {"source":"b","state":"empty","targets":[]}]
        base, lower = audit(self.db,records)["runs"]
        self.assertEqual(base["sized_frames"],1)
        c = base["coverage"]
        self.assertEqual(c["left"]["hits"]+c["middle"]["hits"],1)
        self.assertEqual(c["upper"],dict(hits=1,targets=2,frames=1))
        self.assertEqual(c["small"]["disjoint"],1)
        self.assertEqual(c["larger"]["competing"],1)
        self.assertEqual(c["right"],dict(hits=0,targets=1,frames=1))
        self.assertEqual(lower["coverage"]["larger"]["targets"],2)
        self.assertNotIn("coverage",audit(self.db)["runs"][0])
        records[0]["frame_size"]=[75,100]
        with self.assertRaisesRegex(ValueError,"outside"):
            audit(self.db,records)

    def test_location_boundaries_and_new_hits_at_lower_cutoff(self):
        self.scene("a",[self.box],[])
        record = dict(source="a",state="complete",targets=[self.box],frame_size=[60,60])
        a,b = audit(self.db,[record])["runs"]
        self.assertEqual(a["coverage"]["middle"]["hits"],0)
        self.assertEqual(b["coverage"]["middle"]["hits"],1)
        self.assertEqual(b["coverage"]["lower"]["hits"],1)
        self.assertEqual(b["coverage"]["upper"]["targets"],0)

    def test_missing_box_history_is_neither_miss_nor_empty(self):
        self.scene("a",[self.box],[])
        self.db.execute("UPDATE snapshot_runs SET report=json_remove(report,'$.detections')")
        report = audit(self.db)
        self.assertEqual((report["missing_boxes"], report["scored"], report["runs"]), (1,0,[]))

    def test_diagnostic_overlap_does_not_reclassify_misses(self):
        from scene_audit import coverage
        record = dict(targets=[[0,0,100,100]],frame_size=[100,100])
        for width,group in [(1,"marginal"),(10,"partial"),(30,"near"),(50,"hits")]:
            counts = coverage(record,[dict(box=[0,0,width,100])])["larger"]
            self.assertEqual(counts[group],1)
            self.assertEqual(counts["hits"],int(width==50))

    def test_identity_links_use_reviewed_scene_and_global_matches(self):
        self.scene("a", [self.box,[30,10,50,30]], [[10,10,50,30]])
        self.db.execute("CREATE TABLE crops(id,provenance,label,revision)")
        record = json.loads(self.db.execute("SELECT record FROM scene_reviews").fetchone()[0])
        record.update(kind="operator scene review",frame_size=[100,60])
        self.db.execute("UPDATE scene_reviews SET record=?",(json.dumps(record),))
        meta = dict(source="approved-recording",session="a",origin="instar-manual",
                    timestamp_basis="received",captured_utc=record["received"],channel=13,
                    box=self.box,frame_size=record["frame_size"])
        self.db.execute("INSERT INTO crops VALUES ('first',?,'Nova',1)",(json.dumps(meta),))
        other = dict(meta,box=record["targets"][1],scene_number=2,scene_revision=1)
        self.db.execute("INSERT INTO crops VALUES ('second',?,'Cosmo',1)",(json.dumps(other),))
        base,lower = audit(self.db)["runs"]
        goats = base["linked"]["goats"]
        self.assertEqual(sum(v["hits"] for v in goats.values()),1)
        self.assertEqual(sum(v["targets"] for v in goats.values()),2)
        self.assertEqual(goats["Cosmo"]["missed"],["second"])
        self.assertEqual(sum(g["eligible"] for g in goats.values()),2)
        self.assertEqual(base["linked"]["joint_max"],1)
        self.assertEqual(base["linked"]["minimum_extra"],1)
        self.assertEqual(lower["linked"]["minimum_extra"],0)
        self.assertEqual(lower["linked"]["goats"]["Cosmo"]["hits"],1)
        self.assertNotIn("linked",audit(self.db,[record])["runs"][0])
        self.db.execute("UPDATE crops SET label='Nova',revision=2 WHERE id='second'")
        conflict = audit(self.db)["runs"][0]["linked"]
        self.assertNotEqual(conflict["version"],base["linked"]["version"])
        self.assertEqual(conflict["goats"]["Nova"]["targets"],0)
        self.db.execute("UPDATE crops SET label='Cosmo' WHERE id='second'")
        for change in [dict(scene_number=1),dict(scene_revision=2),dict(channel=11),
                       dict(captured_utc="2026-12-16T03:00:01+00:00"),dict(frame_size=[200,100])]:
            self.db.execute("UPDATE crops SET provenance=? WHERE id='second'",(json.dumps(other|change),))
            self.assertEqual(audit(self.db)["runs"][0]["linked"]["goats"]["Cosmo"]["targets"],0)

    def test_per_name_floor_and_optimistic_size_recovery(self):
        from scene_audit import linked_summary
        targets = [[0,0,12,12],[40,40,60,60]]
        links = {0:("Nova","a",1),1:("Cosmo","b",1)}
        record = dict(targets=targets,frame_size=[200,200])
        frames = [(str(i),links,record,[{"box":targets[0]}] +
                   ([{"box":targets[1]}] if i<5 else [])) for i in range(10)]
        result = linked_summary(frames)
        self.assertEqual(result["joint_max"],15)
        self.assertEqual(result["required"],14)
        self.assertEqual(result["minimum_extra"],2)
        self.assertEqual(result["after_small"],2)
        self.assertEqual(result["after_larger"],0)
        self.assertEqual(result["goats"]["Newton"]["required"],0)
        missing = linked_summary([("x",links,record,[])])
        self.assertEqual(missing["goats"]["Nova"]["small_misses"],1)
        self.assertEqual(missing["goats"]["Cosmo"]["larger_misses"],1)

    def test_no_assignment_in_crowded_overlap_or_ambiguous_crop(self):
        from scene_audit import reviewed_links
        self.db.execute("CREATE TABLE crops(id,provenance,label,revision)")
        stamp = "2026-12-16T03:00:00+00:00"
        record = dict(source="a",targets=[self.box,[16,10,36,30]],received=stamp,frame_size=[100,60])
        meta = dict(source="approved-recording",session="a",origin="instar-manual",
                    timestamp_basis="received",captured_utc=stamp,channel=13,
                    box=self.box,frame_size=record["frame_size"])
        self.db.execute("INSERT INTO crops VALUES ('first',?,'Nova',1)",(json.dumps(meta),))
        self.assertEqual(reviewed_links(self.db,record,13),{})
        record["targets"].pop()
        self.assertEqual(reviewed_links(self.db,record,13),{0:("Nova","first",1)})
        self.db.execute("INSERT INTO crops VALUES ('second',?,'Cosmo',1)",(json.dumps(meta),))
        self.assertEqual(reviewed_links(self.db,record,13),{})

    def test_legacy_boxes_require_full_numbered_import_and_separate_backend(self):
        self.scene("a",[self.box],[self.box])
        self.db.execute("CREATE TABLE crops(provenance)")
        record = json.loads(self.db.execute("SELECT record FROM scene_reviews").fetchone()[0])
        record["frame_size"] = [100,60]
        self.db.execute("UPDATE scene_reviews SET record=?",(json.dumps(record),))
        saved = json.loads(self.db.execute("SELECT report FROM snapshot_runs").fetchone()[0])
        del saved["backend"],saved["detections"]
        saved.update(inserted=1,processed="2026-12-16T03:01:00Z")
        self.db.execute("UPDATE snapshot_runs SET report=?",(json.dumps(saved),))
        meta = dict(source="approved-recording",session="a",origin="instar-snapshot",
                    timestamp_basis="received",captured_utc=record["received"],channel=13,
                    box=self.box,frame_size=record["frame_size"],detector="test-model",score=.9,
                    category="animal",track="1",queued_utc=saved["processed"])
        self.assertEqual(audit(self.db)["missing_boxes"],1)
        self.db.execute("INSERT INTO crops VALUES (?)",(json.dumps(meta),))
        row, = audit(self.db)["runs"]
        self.assertEqual((row["hits"],row["threshold"]),(1,.4))
        self.assertIn("backend unknown",row["backend"])
        self.assertEqual(audit(self.db,[record])["scored"],0)
        self.db.execute("INSERT INTO crops VALUES (?)",(json.dumps(meta),))
        self.assertEqual(audit(self.db)["missing_boxes"],1)
        self.db.execute("DELETE FROM crops WHERE rowid=2")
        for change in [dict(track="2"),dict(queued_utc="other"),dict(captured_utc="other"),
                       dict(score=.39),dict(detector="other"),dict(proposal="visual inspection"),
                       dict(box=[0,0,101,60]),dict(channel=12)]:
            self.db.execute("UPDATE crops SET provenance=?",(json.dumps(meta|change),))
            self.assertEqual(audit(self.db)["missing_boxes"],1)
        self.assertEqual(json.loads(self.db.execute("SELECT report FROM snapshot_runs").fetchone()[0]),saved)
