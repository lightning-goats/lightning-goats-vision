import json
import sqlite3
import unittest

from merge_audit import audit, classify, episode, inspect_frame


class MergeAuditTest(unittest.TestCase):
    group = (0,0,130,90)
    pair = [(0,0,80,90),(90,0,130,75)]

    def test_requires_separate_boxes_in_one_view(self):
        self.assertEqual(episode(classify(self.group,[self.pair])),0)
        for views in ([], [[self.pair[0]],[self.pair[1]]], [[self.group,self.group]],
                      [[self.pair[0],(10,0,85,90)]]):
            self.assertEqual(episode(classify(self.group,views)),1600)

    def test_truth_only_used_in_scoring(self):
        def view(boxes):
            return dict(predictions=[dict(box=b,score=.6) for b in boxes])
        views = [view([self.group]),view(self.pair)]
        first = inspect_frame(self.pair,views)
        second = inspect_frame([],views)
        self.assertTrue(first[0]["possible"])
        self.assertFalse(second[0]["possible"])
        self.assertEqual([r["warned"] for r in first],[True,False,False])
        self.assertEqual([r["warned"] for r in second],[True,False,False])
        views[1]["predictions"][1]["score"] = .39
        self.assertFalse(inspect_frame(self.pair,views)[0]["warned"])

    def test_latest_operator_review_and_training_day_required(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE scene_reviews(session, revision, record);
            CREATE TABLE snapshot_runs(checksum, report);
            CREATE TABLE dataset_roles(kind, identifier, split);
            INSERT INTO dataset_roles VALUES ('day','2026-12-15','train');
            INSERT INTO dataset_roles VALUES ('session','x','train');
        """)
        stamp = "2026-12-15T19:00:00Z"
        db.execute("INSERT INTO snapshot_runs VALUES ('x',?)",(json.dumps(dict(received=stamp)),))
        records = [dict(source="x",state="complete",targets=self.pair)]
        def report(boxes,region):
            return dict(detector="test",frames=[dict(source="x",region=region,
                        predictions=[dict(box=b,score=.5) for b in boxes])])
        args = db,records,report([self.group],[0,0,1280,720]),report(self.pair,[0,0,600,700])
        self.assertEqual(audit(*args,reviewed=True)["frames"],0)
        review = dict(records[0],received=stamp,kind="operator scene review",frame_size=[1280,720])
        db.execute("INSERT INTO scene_reviews VALUES ('x',1,?)",(json.dumps(review),))
        self.assertEqual(audit(*args,reviewed=True)["counts"]["possible_warned"],1)
        db.execute("INSERT INTO scene_reviews VALUES ('x',2,?)",(json.dumps(dict(state="unreviewed")),))
        self.assertEqual(audit(*args,reviewed=True)["outputs"],0)
        db.execute("UPDATE dataset_roles SET split='holdout' WHERE kind='day'")
        with self.assertRaisesRegex(ValueError,"training day"):
            audit(*args,reviewed=True)
