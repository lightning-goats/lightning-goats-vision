import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from dashboard import Store, dispatch
from recognition_demo import png
from reviewed_dataset import ensure_roles


class PriorityTest(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Store(Path(folder.name)/"db")
        self.index = 0
        self.assertEqual(self.store.crops.page("priority"),[])
        with self.store.connect() as db:
            ensure_roles(db)
            db.execute("INSERT INTO dataset_roles VALUES ('day','2026-12-15','train')")
            db.execute("INSERT INTO dataset_roles VALUES ('day','2026-12-16','holdout')")

    def add(self,session,left,*,stamp="2026-12-16T01:00:00Z",role="train",label=None,score=.7):
        self.index += 1
        meta = {"origin":"instar-snapshot","channel":13,"source":"approved-recording",
                "frame_size":[300,150],"box":[left,20,left+25,60],"captured_utc":stamp,
                "session":session,"timestamp_basis":"received","track":str(self.index),"score":score}
        with self.store.connect() as db:
            if role:
                db.execute("INSERT OR IGNORE INTO dataset_roles VALUES ('session',?,?)",(session,role))
        key,_ = self.store.crops.add(png((self.index,50,20)),meta,100000,0)
        if label:
            self.store.crops.edit(key,label,0,stamp)
        return key

    def test_role_boundaries_distinct_receipts_and_intersection(self):
        self.add("a",10,label="Cosmo")
        self.add("a",60,label="Nova")
        self.add("reserved",210,role="holdout")
        self.add("test",210,role="validation",label="Dexter")
        self.add("unassigned",210,role=None)
        self.add("next",210,stamp="2026-12-16T09:00:00Z")
        left = self.add("l",20,score=.2)
        right = self.add("r",200)
        code,_,body = dispatch(self.store,"GET","/api/crops?status=priority")
        self.assertEqual(code,200)
        items = json.loads(body)
        self.assertEqual([i["id"] for i in items],[right,left])
        self.assertEqual([i["priority"]["receipts"] for i in items],[0,1])
        self.assertEqual(items[0]["priority"]["hour"],18)
        self.assertEqual(items[0]["priority"]["hour_receipts"],1)
        self.assertEqual([i["id"] for i in self.store.crops.page("priority",score="low")],[left])
        self.assertEqual(self.store.crops.page("priority",source="synthetic"),[])
        self.assertEqual(len(self.store.crops.page("pending")),5)

    def test_new_hours_then_score_and_different_receipts_before_repeats(self):
        self.add("old",20,label="Nova")
        first = self.add("new",20,stamp="2026-12-16T02:00:00Z",score=.2)
        second = self.add("new",60,stamp="2026-12-16T02:00:00Z")
        third = self.add("same",35,score=.1)
        deferred = self.add("deferred",220,label="Defer")
        self.assertEqual([r["id"] for r in self.store.crops.page("priority")],
                         [first,third,second,deferred])
        self.store.crops.edit(first,"Rowan",0,"2026-12-16T02:01:00Z")
        self.assertEqual([r["id"] for r in self.store.crops.page("priority")],[third,second,deferred])

    def test_global_order_before_pagination(self):
        keys = [self.add(str(i),5,score=(100-i)/100) for i in range(54)]
        pages = self.store.crops.page("priority") + self.store.crops.page("priority",offset=50)
        self.assertEqual([item["id"] for item in pages],keys[::-1])
