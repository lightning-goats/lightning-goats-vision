import unittest

from proposal_identity import filter_claims,measure


class ProposalTest(unittest.TestCase):
    def test_duplicate_cannot_add_coverage(self):
        rows = [dict(session="frame",id=k,canonical="a",label="Newton") for k in "ab"]
        result = measure(rows,["Newton","Newton"])
        self.assertEqual([result[k] for k in ("targets","correct","wrong","duplicate_claims")],[1,1,1,1])
        only = measure(rows,[None,"Newton"])
        self.assertEqual((only["correct"],only["wrong"]),(1,0))
        rows[1]["label"]="Nova"
        with self.assertRaises(ValueError):
            measure(rows,[None,None])

    def test_conflicts_overlap_and_spurious_claim(self):
        boxes = [(0,0,20,20),(30,0,50,20),(65,0,85,20)]
        self.assertEqual(filter_claims(boxes,["Nova","Nova","Rowan"]),[None,None,"Rowan"])
        self.assertEqual(filter_claims([boxes[0],(1,0,21,20)],["Nova","Rowan"]),[None,None])
        self.assertEqual(filter_claims(boxes*3,["Nova"]+[None]*8),[None]*9)
        rows = [dict(session="frame",id="a",canonical="a",label="Not a goat")]
        self.assertEqual(measure(rows,["Nova"])["wrong"],1)

    def test_receipt_requires_exact_validation_provenance_and_revision(self):
        from importlib.util import find_spec
        if not find_spec("onnxruntime"):
            self.skipTest("Detector dependencies required")
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from dashboard import Store
        from detection import MEGADETECTOR
        from recognition_demo import png
        from reviewed_dataset import ensure_roles
        from proposal_identity import DAY,receipts
        from regions import padded_box
        with TemporaryDirectory() as tmp:
            store = Store(Path(tmp)/"db")
            common = dict(channel=13,detector=MEGADETECTOR,backend="cuda")
            stamp = DAY+"T16:20:00+00:00"
            box = [20,20,60,100]
            meta = dict(**common,session="receipt",track="1",source="approved-recording",
                        origin="instar-snapshot",captured_utc=stamp,frame_size=[1280,720],
                        box=box,score=.7,crop_box=padded_box(box,[1280,720],.08))
            key,_=store.crops.add(png((0,10,50)),meta,100000,0)
            store.crops.edit(key,"Nova",0,stamp)
            row = dict(id=key,session="receipt",revision=1,split="validation",label="Nova",day=DAY)
            report = dict(**common,received=stamp,threshold=.4,proposals=1,
                          detections=[dict(box=box,score=.7)])
            with store.connect() as db:
                ensure_roles(db)
                db.executemany("INSERT INTO dataset_roles VALUES (?,?,'validation')",
                               [("session","receipt"),("day",DAY)])
                db.execute("CREATE TABLE snapshot_runs(checksum TEXT,report TEXT)")
                db.execute("INSERT INTO snapshot_runs VALUES (?,?)",("receipt",json.dumps(report)))
            self.assertEqual(receipts(store,[row])[0][0]["id"],key)
            for change in (dict(revision=2),dict(label="Cosmo"),dict(split="holdout")):
                with self.assertRaises(ValueError):
                    receipts(store,[row|change])
            report["detections"][0]["box"][0]+=1
            with store.connect() as db:
                db.execute("UPDATE snapshot_runs SET report=?",(json.dumps(report),))
            with self.assertRaisesRegex(ValueError,"exact"):
                receipts(store,[row])

    def test_frozen_gallery_only_tolerates_extra_training_reviews(self):
        from proposal_identity import verify_reviews
        old = dict(samples=[dict(id="x",label="Rowan",split="train",revision=1)],timezone="Denver")
        extra = dict(id="y",split="train")
        new = old | dict(samples=old["samples"]+[extra])
        self.assertEqual(verify_reviews(old,new,True),1)
        self.assertEqual(verify_reviews(old,old,False),0)
        with self.assertRaises(ValueError):
            verify_reviews(old,new,False)
        for change in (dict(timezone="UTC"),dict(samples=[extra]),
                       dict(samples=[old["samples"][0]|dict(revision=2),extra]),
                       dict(samples=old["samples"]+[extra|dict(split="validation")]),
                       dict(samples=old["samples"]+[extra|dict(split="holdout")])):
            with self.assertRaises(ValueError):
                verify_reviews(old,new|change,True)

    def test_cached_gallery_matches_actual_descriptor_and_detects_damage(self):
        from importlib.util import find_spec
        if not find_spec("numpy") or not find_spec("PIL"):
            self.skipTest("Requires image libraries")
        from hashlib import sha256
        import numpy as np
        from coat_probe import describe
        from proposal_identity import cached_matrix
        from recognition_demo import png
        x = np.stack([describe(png(color))["combined"] for color in [(10,30,80),(20,90,70)]])
        raw = x.tobytes()
        expected = sha256(raw).hexdigest()
        np.testing.assert_array_equal(cached_matrix(raw,2,expected),x)
        for invalid in (raw[:-1],raw+b"x",x[::-1].tobytes()):
            with self.assertRaises(ValueError):
                cached_matrix(invalid,2,expected)
        with self.assertRaises(ValueError):
            cached_matrix(raw,1,expected)

    def test_two_stage_replay_reproduces_direct_result_and_still_screens_pixels(self):
        from importlib.util import find_spec
        if not find_spec("numpy") or not find_spec("PIL"):
            self.skipTest("Requires image libraries")
        import numpy as np
        from hashlib import sha256
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch, Mock
        from coat_probe import describe
        from proposal_identity import run
        from recognition_demo import png
        from reviewed_dataset import save
        images = {}
        def sample(i, label, color):
            raw = png(color)
            key = sha256(raw).hexdigest()
            images[key] = raw
            return dict(id=key,canonical=key,session=str(i),label=label,day=str(i),
                        split="train" if i<4 else "validation",
                        provenance=dict(session=str(i),frame_size=[100,100],captured_utc="t",
                                        box=[10,10,40,40],crop_box=[5,5,45,45]))
        gallery = [sample(i,"Nova",(i,0,0)) for i in range(3)]
        gallery.append(sample(3,"Cosmo",(250,250,250)))
        rows = [sample(4,"Nova",(32,0,20))]
        matrix = np.stack([describe(images[r["id"]])["combined"] for r in gallery])
        probe = dict(version="v",scores=dict(combined=dict(feature_sha256=sha256(matrix.tobytes()).hexdigest())))
        manifest = dict(dataset_version="v")
        def read(store,items,check):
            return ((s,images[s["id"]]) for s in items)
        with TemporaryDirectory() as tmp, patch("proposal_identity.snapshot",return_value=manifest), \
                patch("proposal_identity.partition",return_value=(gallery,rows)), \
                patch("proposal_identity.receipts",return_value=(rows,{"4":{}})), \
                patch("proposal_identity.read_crops",side_effect=read):
            folder = Path(tmp)
            store = Mock(path=folder/"db")
            for name,value in [("manifest",manifest),("similarity",{}),("recording-days",{}),("coat-probe",probe)]:
                save(folder/(name+".json"),value)
            direct = run(store,folder,Mock())
            run(store,folder,Mock(),prepare=True)
            cached = run(store,folder,Mock(),cached=True)
            for key in ("retained","all_boxes","guarded","changed","selection","evaluation_set"):
                self.assertEqual(direct[key],cached[key])
            rows[0] = sample(5,"Nova",(5,0,0))
            with self.assertRaisesRegex(ValueError,"cross-split"):
                run(store,folder,Mock(),cached=True)
