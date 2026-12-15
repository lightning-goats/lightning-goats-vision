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

    def test_merge_cannot_credit_both_goats(self):
        row = scores([self.box, [30,10,50,30]], [{"box": [10,10,50,30]}])
        self.assertEqual((row["hits"], row["misses"], row["possible_merges"]), (1,1,1))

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
