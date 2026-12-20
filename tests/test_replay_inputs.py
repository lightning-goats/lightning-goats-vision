from contextlib import contextmanager
from hashlib import sha256
import sqlite3
from unittest import TestCase
from unittest.mock import Mock

from replay_inputs import check_budget, read_crops


class ReplayInputsTest(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE crops (id TEXT PRIMARY KEY, image BLOB)")
        self.images = [bytes([n]) for n in range(20)]
        self.rows = [dict(id=sha256(im).hexdigest(),split="train" if i<14 else "validation")
                     for i,im in enumerate(self.images)]
        self.db.executemany("INSERT INTO crops VALUES (?,?)",
                            [(row["id"],im) for row,im in zip(self.rows,self.images)])
        self.db.commit()

    @contextmanager
    def connect(self):
        yield self.db

    def test_partial_batch_and_hash_order(self):
        check = Mock()
        self.assertEqual(list(read_crops(self,self.rows,check)),list(zip(self.rows,self.images)))
        self.assertEqual(check.call_count,3)

    def test_holdout_rejected_before_reads_and_changed_images_rejected(self):
        check = Mock()
        with self.assertRaisesRegex(ValueError,"reserved"):
            list(read_crops(self,self.rows+[dict(split="holdout")],check))
        check.assert_not_called()
        self.db.execute("UPDATE crops SET image=? WHERE id=?",(b"changed",self.rows[-1]["id"]))
        with self.assertRaisesRegex(ValueError,"changed"):
            list(read_crops(self,self.rows,check))

    def test_independent_limits_and_old_validation_heavy_sets(self):
        for pair in [(231,36),(320,96),(50,206)]:
            check_budget(*pair)
        for pair in [(321,0),(320,97),(50,207)]:
            with self.assertRaises(ValueError):
                check_budget(*pair)

    def test_guard_stops_before_second_read(self):
        check = Mock(side_effect=[None,RuntimeError("stopped")])
        it = read_crops(self,self.rows,check)
        for _ in range(8):
            next(it)
        with self.assertRaisesRegex(RuntimeError,"stopped"):
            next(it)
