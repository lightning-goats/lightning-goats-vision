from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image
from browser_drafts import fixture
from draft_screen import screen, SimilarityAudit


class Screening(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store,_,drafts = fixture(Path(tmp.name),8790)
        self.session = drafts[0]["source"]
        with self.store.connect() as db:
            received = db.execute("SELECT json_extract(report,'$.received') FROM snapshot_runs WHERE checksum=?",
                                  (self.session,)).fetchone()[0]
            self.meta = dict(source="approved-recording",session=self.session,track="x",
                             captured_utc=received,related_group="group")
            self.insert(db,999,session=drafts[2]["source"])

    def insert(self,db,i,**extra):
        stream = BytesIO()
        Image.new("RGB",(8,8),(i%256,(i*53)%256,(i*173+i//256)%256)).save(stream,"PNG")
        raw = stream.getvalue()
        key = sha256(raw).hexdigest()
        db.execute("INSERT INTO crops(id,image,provenance) VALUES(?,?,?)",
                   (key,raw,json.dumps(self.meta|extra)))
        return key

    def count(self):
        with self.store.connect() as db:
            return db.execute("SELECT count(*) FROM draft_signatures").fetchone()[0]

    def scan(self):
        return screen(self.store,lambda:None)[0]

    def test_resume_above_old_limit_and_compare(self):
        with self.store.connect() as db:
            for i in range(321):
                self.insert(db,i)
        def interrupt():
            if self.count()==16:
                raise InterruptedError
        self.scan_empty_table()
        with self.assertRaises(InterruptedError):
            screen(self.store,interrupt)
        self.assertEqual(self.count(),16)
        audit = self.scan()
        self.assertEqual(len(audit.entries),321)
        with patch("draft_screen.signature",side_effect=AssertionError):
            self.assertEqual(audit.entries,self.scan().entries)
        old = SimilarityAudit()
        for row,sig in audit.entries:
            old.add(row,sig)
        for row,sig in audit.entries[::100]+[(row,type(sig)(0,b"\xff"*768,1))]:
            expected = sum(old.counts.values())
            actual = sum(audit.counts.values())
            old.add(row,sig)
            audit.add(row,sig)
            self.assertEqual(sum(old.counts.values())-expected,sum(audit.counts.values())-actual)

    def scan_empty_table(self):
        from draft_screen import initialize
        with self.store.connect() as db:
            initialize(db)

    def test_expiry_corruption_reservation_and_cap(self):
        with self.store.connect() as db:
            key = self.insert(db,0)
            self.insert(db,1)
        with patch("draft_screen.LIMIT",1):
            first = self.scan()
            self.assertEqual(self.count(),1)
            self.assertEqual(len(first.entries),2)
        with self.store.connect() as db:
            db.execute("UPDATE draft_signatures SET data=zeroblob(length(data))")
        self.assertEqual(first.entries,self.scan().entries)
        with self.store.connect() as db:
            db.execute("DELETE FROM crops WHERE id=?",(key,))
        self.assertEqual(self.count(),1)
        with self.store.connect() as db:
            db.execute("INSERT INTO dataset_roles VALUES('related_group','group','validation')")
        self.assertEqual(self.count(),0)
        with patch("draft_screen.signature",side_effect=AssertionError):
            self.assertFalse(self.scan().entries)
        self.store.config["reserve_bytes"]=2**62
        with self.assertRaisesRegex(ValueError,"disk reserve"):
            self.scan()

    def test_expiry_before_flush(self):
        with self.store.connect() as db:
            key = self.insert(db,0)
        calls = 0
        def expire():
            nonlocal calls
            calls += 1
            if calls==3:
                with self.store.connect() as db:
                    db.execute("DELETE FROM crops WHERE id=?",(key,))
        with self.assertRaisesRegex(ValueError,"crop changed"):
            screen(self.store,expire)
        self.assertEqual(self.count(),0)

    def test_role_invalidation(self):
        with self.store.connect() as db:
            key = self.insert(db,0)
        self.scan()
        with self.store.connect() as db:
            db.execute("INSERT INTO dataset_roles VALUES('id',?,'holdout')",(key,))
        self.assertEqual(self.count(),0)
        self.assertFalse(self.scan().entries)
        with self.store.connect() as db:
            db.execute("DELETE FROM dataset_roles WHERE kind='id'")
        for kind in ("session","day"):
            self.assertEqual(len(self.scan().entries),1)
            with self.store.connect() as db:
                db.execute(f"""UPDATE dataset_roles SET split='validation'
                               WHERE kind=? AND identifier IN (SELECT {kind} FROM draft_signatures)""",(kind,))
            self.assertEqual(self.count(),0)
            self.assertFalse(self.scan().entries)
            with self.store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='train' WHERE kind=? AND split='validation'",(kind,))
