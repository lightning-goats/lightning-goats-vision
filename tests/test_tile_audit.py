import json
import sqlite3
import unittest

from tile_audit import audit,expand,nested_pairs,nested_audit


class TileAuditTest(unittest.TestCase):
    size = [300,300]
    fragment = {"box":[150,30,200,80],"score":.92}
    whole = {"box":[150,30,270,80],"score":.39}

    def test_unique_extension_at_interior_edge_only(self):
        a,b = self.fragment,self.whole
        self.assertEqual(expand([a],[b],self.size),[b])
        self.assertEqual(expand([a],[b,b],self.size),[a])
        self.assertEqual(expand([a],[b],[600,600]),[a])
        other = {"box":[220,30,270,80]}
        self.assertEqual(expand([a,other],[b],self.size),[a,other])
        tiny = {"box":[190,30,200,40]}
        self.assertEqual(expand([a,tiny],[b],self.size),[a,tiny])
        for x,y,r,s in ((100,10,120,55),(10,100,45,120),(30,180,55,200)):
            p = dict(box=[x,y,r,s])
            q = dict(box=[x-10,y-10,r+10,s+10])
            self.assertEqual(expand([p],[q],self.size),[q])

    def test_nested_requires_unique_stronger_and_isolated_companion(self):
        a,b = self.fragment,self.whole | {"score":.95}
        self.assertEqual(nested_pairs([a,b],self.size),[(0,1)])
        self.assertEqual(nested_pairs([b,a],self.size),[(1,0)])
        self.assertEqual(nested_pairs([a,self.whole],self.size),[])
        self.assertEqual(nested_pairs([a,b],(600,600)),[])
        neighbor = dict(box=[215,30,250,80],score=.75)
        self.assertEqual(nested_pairs([a,b,neighbor],self.size),[])
        self.assertEqual(nested_pairs([a,b,b.copy()],self.size),[])

    def test_changed_assignment_and_reserved_receipts(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE dataset_roles(kind,identifier,split);
            INSERT INTO dataset_roles VALUES ('day','2026-12-15','train'),('session','a','train');
            CREATE TABLE snapshot_runs(checksum,report);
            CREATE TABLE scene_reviews(session,revision,record);
        """)
        r = dict(source="a",kind="operator scene review",received="2026-12-15T21:00:00Z",
                 state="complete",frame_size=self.size,targets=[self.whole["box"]])
        report = dict(received=r["received"],threshold=.40,proposals=1,detections=[self.fragment],
                      comparison=dict(threshold=.30,truncated=False,extra=[self.whole]),
                      channel=13,detector="fixture",backend="cuda")
        db.execute("INSERT INTO scene_reviews VALUES ('a',1,?)",(json.dumps(r),))
        db.execute("INSERT INTO snapshot_runs VALUES ('a',?)",(json.dumps(report),))
        self.assertEqual(nested_audit(db)["counts"],dict(receipts=1,boxes=1))
        db.execute("UPDATE dataset_roles SET split='holdout' WHERE kind='day'")
        self.assertEqual(nested_audit(db)["counts"],{})
        db.execute("UPDATE dataset_roles SET split='train'")
        run, = audit(db)["runs"]
        self.assertEqual((run["expanded_gained"],run["expanded_unmatched"],run["all_unmatched"]),(1,0,1))
        changed = r | dict(targets=[self.fragment["box"]])
        self.assertEqual(audit(db,[changed])["runs"][0]["expanded_lost"],1)
        self.assertEqual(audit(db)["runs"],[run])
        for kind in ("day","session"):
            db.execute("UPDATE dataset_roles SET split='holdout' WHERE kind=?",(kind,))
            self.assertFalse(audit(db)["runs"])
            self.assertFalse(audit(db,[r])["runs"])
            db.execute("UPDATE dataset_roles SET split='train'")
        report["comparison"]["truncated"] = True
        db.execute("UPDATE snapshot_runs SET report=?",(json.dumps(report),))
        self.assertFalse(audit(db)["runs"])
