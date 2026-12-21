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

    def test_isolated_no_clipping_conflicts_or_capacity_loss(self):
        from tile_audit import isolated
        from tracking import MAX_ANIMALS
        a = dict(box=[0,0,30,30])
        b = dict(box=[30,0,60,30])
        c = dict(box=[59,29,80,50])
        self.assertEqual(isolated([a],[b]),[a,b])
        self.assertEqual(isolated([a],[a.copy(),b]),[a,b])
        self.assertEqual(isolated([a],[c,b]),[a])
        self.assertEqual(isolated([],[b,b]),[])
        full = [dict(box=[0,i,10,i+1]) for i in range(MAX_ANIMALS)]
        self.assertEqual(isolated(full,[b]),full)

    def test_conditional_recovery_and_false_addition(self):
        from browser_drafts import fixture
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            store,_,drafts = fixture(Path(tmp),8790)
            with store.connect() as db:
                records = []
                for i,draft in enumerate(drafts):
                    k = draft["source"]
                    received = db.execute("SELECT json_extract(report,'$.received') FROM snapshot_runs WHERE checksum=?",(k,)).fetchone()[0]
                    first = dict(box=[0,0,100,100],score=.8)
                    second = dict(box=[150,0,200,100],score=.34)
                    targets = [] if i else [first["box"],second["box"]]
                    records.append(dict(source=k,received=received,state="empty" if i else "complete",
                                        targets=targets,frame_size=[1280,720]))
                    base = [] if i else [first]
                    extra = [second] if i else [second,dict(box=[0,0,100,20],score=.31)]
                    report = dict(received=received,threshold=.4,proposals=len(base),detections=base,
                                  comparison=dict(threshold=.3,truncated=False,extra=extra),
                                  channel=13,detector="fixture",backend="cuda")
                    db.execute("UPDATE snapshot_runs SET report=? WHERE checksum=?",(json.dumps(report),k))
                runs = audit(db,records,by_day=True)["runs"]
                self.assertEqual(len(runs),2)
                verified = audit(db,records,verify_extras=True)
                self.assertEqual(verified["excluded_view_replays"],2)
                self.assertFalse(verified["runs"])
                a,b = runs
                self.assertNotEqual(a["day"],b["day"])
                self.assertEqual((a["all_clear_lost"],a["isolated_clear_lost"]),(1,0))
                self.assertEqual((a["isolated_gained"],a["fallback_gained"]),(1,0))
                self.assertEqual((b["empty"],b["fallback_empty_detections"]),(1,1))

    def test_internal_edges_use_origin_and_require_both_replays(self):
        from regions import views
        from tile_audit import interior_additions
        logs = [dict(region=list(r),predictions=[],truncated=False) for r in views(*self.size,tiled=True)]
        edge = dict(box=[100,30,180,70],score=.35)
        outer = dict(box=[0,100,40,180],score=.32)
        logs[3]["predictions"] = [edge]
        logs[1]["predictions"] = [outer]
        report = dict(views=logs,threshold=.40,proposals=0,detections=[],
                      comparison=dict(threshold=.30,truncated=False,extra=[edge,outer]))
        self.assertEqual(interior_additions(report,self.size),[outer])
        logs[3]["predictions"] = []
        logs[0]["predictions"] = [edge]
        self.assertEqual(interior_additions(report,self.size),[edge,outer])
        logs[0]["truncated"] = True
        self.assertIsNone(interior_additions(report,self.size))
        logs[0]["truncated"] = False
        self.assertIsNone(interior_additions(report | dict(detections=[outer],proposals=1),self.size))
        report["comparison"]["extra"] = [outer]
        self.assertIsNone(interior_additions(report,self.size))

    def test_possible_merge_cannot_earn_individual_credit(self):
        from tile_audit import individual_hits
        from detector_audit import match
        a,b = [0,0,80,100],[60,0,100,100]
        merged = dict(box=[0,0,100,100])
        self.assertEqual(len(match([a,b],[merged])),1)
        self.assertEqual(individual_hits([a,b],[merged]),set())
        self.assertEqual(individual_hits([a],[merged]),{0})

    def test_small_targets_before_suppression(self):
        from tile_audit import small_targets
        a,b,c,d = [[x,0,x+20,20] for x in (0,50,100,150)]
        partial = dict(box=[100,0,105,20])
        retained = dict(box=a)
        report = dict(views=[dict(predictions=[retained,dict(box=b),partial])],
                      detections=[],comparison=dict(extra=[retained,partial]))
        result = small_targets([a,b,c,d,[0,100,30,130]],report,self.size)
        self.assertEqual(result,dict(small_targets=4,small_scenes=1,small_strong=0,
                         small_combined=1,small_before_suppression=2,small_lost_all_eligible=1,
                         small_disjoint=1,small_below_iou=1,small_eligible=2))
