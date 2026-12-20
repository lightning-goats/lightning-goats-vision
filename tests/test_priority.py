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

    def test_underrepresented_denver_days_and_mixed_positions_before_repeats(self):
        with self.store.connect() as db:
            db.execute("INSERT INTO dataset_roles VALUES ('day','2026-12-17','train')")
        self.add("old",10,label="Nova")
        self.add("old",50,label="Unknown")
        earlier = self.add("earlier",205,score=.1)
        stamp = "2026-12-18T00:00:00Z"
        left = self.add("left",10,stamp=stamp,score=.9)
        right = self.add("right",220,stamp=stamp,score=.2)
        second = self.add("right",120,stamp=stamp,score=.8)
        middle = self.add("middle",140,stamp=stamp,score=.4)
        more = self.add("more",200,stamp=stamp,score=.3)
        rows = self.store.crops.page("priority")
        self.assertEqual([r["id"] for r in rows],[right,middle,left,more,earlier,second])
        self.assertEqual(rows[0]["priority"]["day"],"2026-12-17")
        self.assertEqual([r["priority"]["day_receipts"] for r in rows],[0,0,0,0,1,0])
        self.store.crops.edit(left,"Nova",0,stamp)
        self.assertEqual(self.store.crops.page("priority",score="low")[0]["id"],earlier)

    def test_hour_rotation_within_one_region(self):
        a = self.add("a",20,score=.2)
        b = self.add("b",20,score=.3)
        c = self.add("c",20,score=.9,stamp="2026-12-16T02:00:00Z")
        self.assertEqual([r["id"] for r in self.store.crops.page("priority")],[a,c,b])

    def test_role_filters_and_counts_use_export_calendar(self):
        # Midnight UTC splits these timestamps. Both are on the same Denver day.
        one = self.add("a",10,stamp="2026-12-15T23:30:00Z",label="Nova")
        two = self.add("b",10,label="Nova")
        held = self.add("c",10,stamp="2026-12-16T08:00:00Z",role="holdout",label="Unknown")
        conflict = self.add("d",10,role="holdout")
        missing = self.add("e",10,role=None)
        negative = self.add("f",10,label="Not a goat")
        def query(split):
            code,_,body = dispatch(self.store,"GET","/api/crops?split="+split)
            self.assertEqual(code,200)
            return [row["id"] for row in json.loads(body)]
        self.assertEqual(query("train"),[one,two,negative])
        self.assertEqual(query("holdout"),[held])
        self.assertEqual(query("unassigned"),[conflict,missing])
        self.assertEqual(query("validation"),[])
        self.assertEqual(query("holdout&status=priority"),[])
        self.assertEqual(dispatch(self.store,"GET","/api/crops?split=bad")[0],400)
        summary = json.loads(dispatch(self.store,"GET","/api/dataset")[2])
        self.assertEqual(summary["goats"]["Nova"]["days"],1)
        self.assertEqual(summary["splits"]["train"]["named"]["Nova"],2)
        self.assertEqual(summary["splits"]["train"]["negative"],1)
        self.assertEqual(summary["splits"]["holdout"]["unknown"],1)
        self.assertEqual(summary["splits"]["unassigned"]["pending"],2)
        self.assertEqual(self.store.crops.review(held)["split"],"holdout")
        self.assertEqual(self.store.crops.review(two)["recording_day"],"2026-12-15")

    def test_split_filter_before_page_limit_and_conflicting_frozen_keys(self):
        from recognition import digest
        ids = [self.add(str(i),5) for i in range(53)]
        with self.store.connect() as db:
            db.execute("INSERT INTO dataset_roles VALUES ('id',?,'holdout')",(ids[0],))
            db.execute("INSERT INTO dataset_roles VALUES ('related_group',?,'validation')",(digest(["1","2"]),))
        for status in ("pending","priority"):
            pages = [r["id"] for offset in (0,50) for r in self.store.crops.page(status,offset,split="train")]
            self.assertCountEqual(pages,ids[2:])
        self.assertEqual([r["id"] for r in self.store.crops.page(split="unassigned")],ids[:2])

    def test_refresh_prefers_unseen_receipts_and_less_repetitive_boxes(self):
        reviewed = self.add("old",10,label="Nova")
        from_old = self.add("old",150,score=.01)
        similar = self.add("same-area",10,score=.1,stamp="2026-12-16T01:59:59Z")
        different = self.add("different",60,score=.9)
        rows = self.store.crops.page("priority")
        self.assertEqual([r["id"] for r in rows],[different,similar,from_old])
        self.assertEqual([r["priority"]["reviewed_here"] for r in rows],[0,0,1])
        self.assertEqual([r["id"] for r in self.store.crops.page("pending")],
                         [from_old,similar,different])
        self.assertEqual(self.store.crops.review(reviewed)["label"],"Nova")
