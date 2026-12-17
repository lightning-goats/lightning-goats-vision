import json
import sqlite3
import unittest

from layout_audit import REGIONS,audit,best_fraction,geometry


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE snapshot_runs(checksum,report);
            CREATE TABLE scene_reviews(session,revision,record);
            CREATE TABLE dataset_roles(kind,identifier,split);
            INSERT INTO dataset_roles VALUES ('session','x','train'),('day','2026-12-16','train'),
                ('session','unseen','holdout');
            INSERT INTO snapshot_runs VALUES ('unseen','unreadable');
        """)
        stamp = "2026-12-16T16:00:00+00:00"
        self.record = dict(source="x",received=stamp,frame_size=[1280,720],state="complete",
                           targets=[[50,50,100,100],[100,50,150,100]])
        merged = dict(box=[50,50,150,100],score=.9)
        logs = [dict(region=list(r),truncated=False,predictions=[]) for r in REGIONS]
        logs[0]["predictions"] = [merged]
        logs[1]["predictions"] = [dict(box=t,score=.8) for t in self.record["targets"]]
        self.report = dict(channel=13,backend="cuda",detector="fixture",received=stamp,
                           threshold=.40,views=logs,proposals=1,detections=[merged],
                           forward_ms=[5000,90,110,120,130])
        self.db.execute("INSERT INTO snapshot_runs VALUES ('x',?)",(json.dumps(self.report),))

    def test_removing_suppressor_reveals_pair_and_counts_unseen_targets(self):
        run, = audit(self.db,[self.record])["runs"]
        self.assertEqual(len(run["layouts"]),16)
        all_views,full,left,bottom = run["layouts"][:4]
        self.assertEqual((all_views["hits"],all_views["possible_merges"]),(1,1))
        self.assertEqual((left["hits"],left["gained"],left["agreement"]),(2,1,1))
        self.assertEqual((left["median_ms"],full["p95_ms"]),(90,5000))
        self.assertEqual((bottom["outside"],bottom["lost"],bottom["blank"]),(2,1,1))
        self.assertNotIn("hits",audit(self.db)["runs"][0]["layouts"][0])

    def test_latest_review_only_and_frozen_roles(self):
        real = self.record | dict(kind="operator scene review",state="empty",targets=[])
        self.db.execute("INSERT INTO scene_reviews VALUES ('x',1,?)",(json.dumps(real),))
        self.assertEqual(audit(self.db)["runs"][0]["layouts"][0]["unmatched"],1)
        self.db.execute("INSERT INTO scene_reviews VALUES ('x',2,?)",(json.dumps(real|dict(state="unreviewed")),))
        self.assertNotIn("hits",audit(self.db)["runs"][0]["layouts"][0])
        for kind in ("day","session"):
            self.db.execute("UPDATE dataset_roles SET split='validation' WHERE kind=? AND split='train'",(kind,))
            self.assertFalse(audit(self.db,[self.record])["runs"])
            self.db.execute("UPDATE dataset_roles SET split='train' WHERE split='validation'")

    def test_reject_incomplete_and_mismatched_inputs(self):
        with self.assertRaises(ValueError):
            audit(self.db,[self.record,self.record])
        with self.assertRaises(ValueError):
            audit(self.db,[self.record | dict(received="different")])
        self.report["views"][2]["truncated"] = True
        self.db.execute("UPDATE snapshot_runs SET report=? WHERE checksum='x'",(json.dumps(self.report),))
        self.assertFalse(audit(self.db,[self.record])["runs"])

    def test_geometry_counts_best_single_view_even_when_two_halves_visible(self):
        self.assertEqual(best_fraction([10,200,110,280],(2,)),.5)
        self.assertLess(best_fraction([10,199,110,280],(2,)),.5)
        self.assertLess(best_fraction([0,0,1280,720],(1,2,3,4)),.5)
        with self.assertRaises(ValueError):
            best_fraction([-1,0,30,50],(0,))

    def test_geometry_includes_older_reviews_without_logs_only_on_training_days(self):
        self.db.execute("DELETE FROM snapshot_runs")
        real = self.record | dict(kind="operator scene review")
        self.db.execute("INSERT INTO scene_reviews VALUES ('x',1,?)",(json.dumps(real),))
        result = geometry(self.db)
        self.assertEqual(result["targets"],2)
        self.assertEqual(result["layouts"][1]["fully_inside"],2)
        self.assertEqual(result["layouts"][5]["impossible"],2)
        self.db.execute("UPDATE dataset_roles SET split='holdout' WHERE kind='day'")
        self.assertEqual(geometry(self.db)["frames"],0)
