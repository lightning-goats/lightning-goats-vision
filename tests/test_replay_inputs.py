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

    def test_probe_exports_only_the_retained_training_matrix(self):
        from importlib.util import find_spec
        if not find_spec("numpy") or not find_spec("PIL"):
            self.skipTest("Needs image libraries")
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from coat_probe import probe
        from recognition import NAMES
        from recognition_demo import png
        from replay_inputs import save_gallery
        from reviewed_dataset import FEATURE_VERSION
        samples = []
        for i,name in enumerate((*NAMES,*NAMES,"Nova","Nova","Nova")):
            raw = png((i*15,10,0))
            key = sha256(raw).hexdigest()
            split = "train" if i<11 else ("validation" if i==11 else "holdout")
            day = f"2026-12-{10+i//5 if i<11 else 10+i}"
            samples.append(dict(label=name,session=key,related_group=key,id=key,split=split,day=day))
            if i<10:
                self.db.execute("INSERT INTO crops VALUES (?,?)",(key,raw))
        manifest = dict(schema=1,synthetic=True,dataset_version="v",samples=samples,
                        embedding_revision=FEATURE_VERSION)
        audit = dict(dataset_version="v",final=False,counts=dict(cross_split=0),
                     repeated_training={samples[10]["id"]:samples[0]["id"]})
        output = []
        report = probe(self,manifest,audit,Mock(),gallery_out=output)
        expected = report["scores"]["combined"]["feature_sha256"]
        with TemporaryDirectory() as folder:
            target = Path(folder)/"gallery"
            save_gallery(target,output[0],10,expected)
            with self.assertRaises(ValueError):
                save_gallery(target,output[0][:-1],10,expected)
            self.assertEqual(target.read_bytes(),output[0])
