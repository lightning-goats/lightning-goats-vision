import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from clip_events import anonymous,events
from recognition import digest
from sequence_identity import register
from test_clip_review import fixture


def sequence(points):
    def item(x):
        return dict(track=1,box=[x,20,x+100,180],blocked=False)
    return [dict(ms=100+200*i,detections=[] if x is None else [item(x)])
            for i,x in enumerate(points+[None]*(12-len(points)))]


class Events(TestCase):
    def test_movement_needs_continuity_and_sustained_clearance(self):
        frames=sequence([0,1,6,15,25,20,12,0])
        def scan():
            return [(e["kind"],e["frame"]) for e in events(frames,[1280,720])]
        self.assertEqual(scan(),[("border",0),("inward",1),("border",7),("outward",7)])
        frames[2]["detections"][0]["blocked"]=True
        self.assertNotIn(("inward",1),scan())
        frames[5]["detections"]=[]
        self.assertNotIn(("outward",7),scan())
        self.assertIn(("gap",5),scan())
        frames[6]["detections"][0]["track"]=2
        frames[7]["detections"][0]["track"]=2
        self.assertNotIn(("gap",5),scan())

    def test_grouped_and_anonymous(self):
        frames=sequence([None,0,3,0,3,0,3])
        self.assertFalse(any(e["kind"]=="inward" for e in events(frames,[1280,720])))
        for i in (1,2):
            frames[i]["detections"]+= [dict(track=n,box=[10*n,40,10*n+90,120],blocked=True) for n in range(2,6)]
        self.assertEqual({e["kind"] for e in events(frames,[1280,720]) if e["frame"]==1},
                         {"arrivals","crowd","overlap","border"})
        a=anonymous(frames)
        for f in frames:
            for d in f["detections"]:
                d.update(name="Cosmo",vote="Rowan",track=500)
        self.assertEqual(a,anonymous(frames))

    def test_transaction_and_rejection(self):
        with TemporaryDirectory() as folder:
            store,key=fixture(Path(folder))
            with store.connect() as db:
                index=json.loads(db.execute("SELECT manifest FROM clip_index").fetchone()[0])
            frames=sequence([10,11,None,13])
            for f in frames:
                for d in f["detections"]:
                    d.update(name=None)
            report=dict(session=key,model="demo",timestamp="2026-12-21",revision="demo",index=digest(index),frames=frames)
            self.assertEqual(register(store,key,index,report),"registered")
            self.assertEqual(register(store,key,index,report),"matched existing decisions")
            with store.connect() as db:
                runs=db.execute("SELECT report FROM experiments WHERE id LIKE 'clip-events-%'").fetchall()
                self.assertEqual(len(runs),1)
                detail=json.loads(runs[0][0])["clip_events"]
                self.assertEqual(detail["events"],[dict(frame=2,kind="gap",ms=500)])
                self.assertEqual(detail["hashes"][2],index["frames"][2]["hash"])
                self.assertEqual(db.execute("SELECT count(*) FROM clip_edits").fetchone()[0],0)
                db.execute("UPDATE dataset_roles SET split='holdout' WHERE kind='day'")
            with self.assertRaises(ValueError):
                register(store,key,index,report)
