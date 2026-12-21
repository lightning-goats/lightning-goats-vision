from pathlib import Path
import tempfile
import unittest
from zoneinfo import ZoneInfo

from dashboard import Store
from masked_review import batch, submit
from recognition import NAMES
from recognition_demo import png
from reviewed_dataset import ensure_roles, freeze_receipt


DAY = "2025-03-04"
STAMP = DAY+"T18:00:00+00:00"


class MaskedReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name)/"dashboard.sqlite3")
        self.crops = self.store.crops
        with self.store.connect() as db:
            ensure_roles(db)
            freeze_receipt(db,{DAY:"train"},ZoneInfo("America/Denver"),"session",STAMP)

    def add(self, i, session="session"):
        meta = dict(source="approved-recording",session=session,track=str(i),captured_utc=STAMP,
                    origin="instar-snapshot",queued_utc=STAMP)
        return self.crops.add(png((i,110,33)),meta,1000000,0)[0]

    def current(self):
        with self.store.connect() as db:
            return batch(db,DAY)

    def counts(self):
        return self.crops.summary(NAMES,1000000,0)["masked_review"]

    def test_hidden_until_review_and_corrections(self):
        first,second = self.add(1),self.add(2)
        prior = self.crops.export(),self.crops.review(first)
        version = self.current()["version"]
        submit(self.store,DAY,version,["Cosmo",None])
        self.assertEqual(prior,(self.crops.export(),self.crops.review(first)))
        self.assertEqual(self.counts(),dict(pending=2,agreed=0,disagreed=0,withheld=0,expired=0,excluded=0))
        with self.assertRaises(ValueError):
            self.crops.suggest(first,"Cosmo","face")
        with self.assertRaises(ValueError):
            submit(self.store,DAY,version,["Nova",None])
        self.crops.edit(first,"Newton",0,STAMP)
        self.crops.edit(second,"Defer",0,STAMP)
        self.assertEqual(self.counts()["disagreed"],1)
        self.assertEqual(self.counts()["pending"],1)
        self.crops.edit(first,"Cosmo",1,STAMP)
        self.crops.edit(second,"Unknown",1,STAMP)
        self.assertEqual(self.counts()["agreed"],1)
        self.assertEqual(self.counts()["withheld"],1)
        self.crops.edit(first,None,2,STAMP,undo=True)
        self.assertEqual(self.counts()["disagreed"],1)

    def test_stale_and_expired(self):
        first,second = self.add(1),self.add(2)
        version = self.current()["version"]
        self.crops.suggest(first,"Cosmo","face")
        with self.assertRaises(ValueError):
            submit(self.store,DAY,version,["Cosmo",None])
        self.assertEqual(self.current()["ids"],[second])
        submit(self.store,DAY,self.current()["version"],[None])
        self.assertEqual(self.crops.expire_camera_crops(),2)
        self.add(2)
        self.assertEqual(self.counts()["expired"],1)
        self.assertEqual(self.current()["ids"],[])

    def test_split_and_atomic_submission(self):
        self.add(1,"unassigned")
        first,second = self.add(2),self.add(3)
        version = self.current()["version"]
        for invalid in (["Dexter",None],["Rowan",None],["Cosmo"]):
            with self.assertRaises(ValueError):
                submit(self.store,DAY,version,invalid)
        with self.store.connect() as db:
            db.execute("UPDATE crops SET image=? WHERE id=?",(b"changed",second))
        with self.assertRaises(ValueError):
            submit(self.store,DAY,version,["Nova","Newton"])
        self.assertEqual(self.counts()["pending"],0)
        self.crops.edit(second,"Nova",0,STAMP)
        with self.assertRaises(ValueError):
            submit(self.store,DAY,version,["Nova","Newton"])
        self.assertEqual(self.current()["ids"],[first])
        for role in ("validation","holdout"):
            with self.store.connect() as db:
                db.execute("UPDATE dataset_roles SET split=?",(role,))
            with self.assertRaises(ValueError):
                self.current()

    def test_blind_scoring(self):
        from blind_predictions import pending
        from blind_scores import evaluate
        from datetime import datetime, UTC, timedelta
        first,second = self.add(1),self.add(2)
        submit(self.store,DAY,self.current()["version"],["Nova",None])
        now = datetime.now(UTC)+timedelta(seconds=1)
        stamp = (now+timedelta(seconds=1)).isoformat()
        with self.store.connect() as db:
            queries = pending(db,DAY)
            report = dict(day=DAY,timestamp=now.isoformat(),queries=queries,repeats=1,
                          calls=[dict(ridge="Cosmo",daily="Abstain",agreement="Abstain")]*2)
            def results():
                return evaluate(db,report,lambda:None)
            self.assertEqual(results()["excluded"],{"pending":2})
            self.crops.edit(first,"Nova",0,stamp)
            self.crops.edit(second,"Unknown",0,stamp)
            result=results()
            self.assertEqual(result["first_views"]["scored"],1)
            self.assertEqual(result["all_reviews"]["methods"]["ridge"]["wrong"],2)
            self.assertEqual(result["all_reviews"]["methods"]["visual"]["correct"],1)
            self.crops.edit(first,"Cosmo",1,stamp)
            self.assertEqual(results()["excluded"],{"changed_or_ineligible":1})
            with self.assertRaisesRegex(ValueError,"Concurrent"):
                evaluate(db,report,lambda:self.crops.edit(second,"Cosmo",1,stamp))
            db.execute("UPDATE dataset_roles SET split='validation'")
            with self.assertRaisesRegex(ValueError,"reassigned"):
                results()
