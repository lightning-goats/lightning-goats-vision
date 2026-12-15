from importlib.util import find_spec
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from crop_similarity import Signature, SimilarityAudit
from dashboard import Store
from recognition_demo import png
from reviewed_dataset import extract, snapshot
from training_jobs import Jobs


class SimilarityTest(unittest.TestCase):
    def test_seven_bit_boundary_ratio_color_and_categories(self):
        def count(pattern, color=15, aspect=1.15, session="b", split="train"):
            audit = SimilarityAudit()
            audit.add(dict(id="a",session="a",split="train"),Signature(0,bytes(6),1.0))
            audit.add(dict(id="b",session=session,split=split),Signature(pattern,bytes([color])*6,aspect))
            return audit.report()["counts"]
        seven = int.from_bytes(bytes([1]*7+[0]),"big")
        self.assertEqual(count(seven)["other_session"],1)
        self.assertEqual(count(seven,session="a")["same_session"],1)
        self.assertEqual(count(seven,split="validation")["cross_split"],1)
        for rejected in (count(seven+1),count(255),count(seven,16),count(seven,aspect=1.16)):
            self.assertEqual(sum(rejected.values()),0)

    def test_bounds_and_no_double_count_for_multiple_shared_bytes(self):
        audit = SimilarityAudit()
        for i in range(25):
            audit.add(dict(id=str(i),session="clip",split="train"),Signature(0,b"abc",1))
        report = audit.report()
        self.assertEqual(report["counts"]["same_session"],300)
        self.assertEqual(report["candidate_pairs"],300)
        self.assertEqual(len(report["examples"]),16)

    @unittest.skipUnless(find_spec("PIL"),"Install Pillow for real PNGs")
    def test_job_refuses_near_duplicate_before_fitting_and_ignores_holdout(self):
        with TemporaryDirectory() as folder:
            store = Store(Path(folder)/"db")
            days = {}
            for i,(split,level,name) in enumerate([("train",15,"Nova"),("train",220,"Dexter"),
                                                  ("validation",16,"Dexter"),("holdout",17,"Nova")]):
                day = f"2026-03-0{i+1}"
                days[day] = split
                stamp = day+"T16:00:00Z"
                crop,_ = store.crops.add(png((level,level,level)),dict(source="approved-recording",
                    session=day,track="one",captured_utc=stamp),100000,0)
                store.crops.edit(crop,name,0,stamp)
            jobs = Jobs(store)
            key = jobs.enqueue(days,dict(margin=.2,minimum_similarity=.75))
            with patch("training_jobs.obs_running",return_value=False), \
                    patch("training_jobs.collection_allowed",return_value=True), \
                    patch("training_jobs.run") as fit, \
                    patch.object(store.crops,"image",wraps=store.crops.image) as read:
                with self.assertRaisesRegex(ValueError,"across splits"):
                    jobs.execute(key,"fixture")
                fit.assert_not_called()
                self.assertNotIn(crop,[call.args[0] for call in read.call_args_list])
            report = json.loads((jobs.root/"similarity"/(key+".json")).read_text())
            self.assertEqual(report["counts"]["cross_split"],1)
            self.assertEqual(report["samples"],3)
            self.assertEqual(jobs.get(key)["state"],"failed")
            self.assertFalse((jobs.root/"results").exists())
            with self.assertRaisesRegex(ValueError,"across splits"):
                extract(store,snapshot(store,days,"America/Denver"),final=True)

    @unittest.skipUnless(find_spec("PIL"),"Install Pillow for real PNGs")
    def test_first_training_view_kept_and_validation_support_unchanged(self):
        with TemporaryDirectory() as folder:
            store = Store(Path(folder)/"db")
            days = {"2026-03-01":"train","2026-03-02":"validation"}
            ids = []
            for i,(day,color,track) in enumerate([(1,25,"a"),(1,24,"a"),(1,26,"b"),
                                                  (2,180,"a"),(2,181,"a")]):
                stamp = f"2026-03-0{day}T18:00:0{i}Z"
                crop,_ = store.crops.add(png((color,)*3),dict(source="approved-recording",
                    session=str(day),track=track,captured_utc=stamp),100000,0)
                store.crops.edit(crop,"Nova",0,stamp)
                ids.append(crop)
            manifest = snapshot(store,days,"America/Denver")
            path = Path(folder)/"report.json"
            vectors = extract(store,manifest,audit_path=path)
            self.assertEqual(json.loads(path.read_text())["repeated_training"],{ids[1]:ids[0]})
            self.assertEqual([i for i in ids if vectors[i] is None],[ids[1]])
            self.assertEqual(snapshot(store,days,"America/Denver"),manifest)
