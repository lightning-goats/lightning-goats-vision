from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from dashboard import Store
from recognition import run
from recognition_demo import fixture


class RecognitionTest(unittest.TestCase):
    def test_unseen_session_metrics_and_dell_import(self):
        manifest, embeddings, _ = fixture()
        loose = run(manifest, embeddings, {"minimum_similarity": 0.7, "margin": 0.12}, "test")
        strict = run(manifest, embeddings, {"minimum_similarity": 0.98, "margin": 0.12}, "test")
        m = loose["holdout"]
        self.assertEqual(m["per_goat"]["Cosmo"]["precision"], 0.5)
        self.assertEqual(m["per_goat"]["Nova"]["coverage"], 0.0)
        self.assertEqual(m["confusion"]["Nova"]["Cosmo"], 1)
        self.assertEqual(m["unknown_support"], 2)
        self.assertEqual(m["unknown_rejection"], 1.0)
        self.assertIsNone(strict["holdout"]["per_goat"]["Cosmo"]["precision"])
        self.assertEqual(loose["holdout_set"], strict["holdout_set"])
        self.assertNotEqual(loose["model_sha256"], strict["model_sha256"])
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / "test.sqlite")
            report_id = store.import_recognition(loose)
            report = store.experiments(report_id)
            self.assertEqual(report["recognition"]["failures"][0]["actual"], "Nova")
            self.assertEqual(store.import_recognition(loose), report_id)

    def test_rejects_day_session_and_related_group_leakage(self):
        manifest, embeddings, _ = fixture()
        config = {"minimum_similarity": 0.7, "margin": 0.12}
        for key in ("day", "session", "related_group"):
            with self.subTest(key=key):
                changed = deepcopy(manifest)
                changed["samples"][-1][key] = changed["samples"][0][key]
                with self.assertRaisesRegex(ValueError, "crosses split boundaries"):
                    run(changed, embeddings, config, "test")

    def test_validation_omits_one_identity_at_a_time(self):
        manifest, embeddings, _ = fixture(challenge=True)
        permissive = run(manifest,embeddings,{"minimum_similarity":.6,"margin":.08},"fixture",final=False)
        strict = run(manifest,embeddings,{"minimum_similarity":.98,"margin":.12},"fixture",final=False)
        validation = permissive["validation"]
        self.assertEqual(validation["failure_count"],0)
        self.assertEqual(validation["unknown_usable"],1)
        self.assertEqual(validation["unknown_crop_rejection"],1)
        self.assertNotIn("holdout",permissive)
        folds = validation["omitted_identity"]
        for name,fold in folds.items():
            self.assertNotIn(name,fold["training_names"])
            self.assertEqual(len(fold["training_names"]),4)
            self.assertEqual((fold["support"],fold["usable"],fold["known_support"]),(1,1,4))
            self.assertEqual(fold["known_correct"],4)
        self.assertEqual(folds["Nova"]["rejection"],0)
        self.assertEqual(folds["Nova"]["failures"][0]["shown"],"Cosmo")
        self.assertEqual(strict["validation"]["omitted_identity"]["Nova"]["rejection"],1)
        self.assertEqual(strict["validation"]["per_goat"]["Nova"]["coverage"],0)
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder)/"review.sqlite3")
            saved = store.experiments(store.import_recognition(permissive))
            self.assertEqual(saved["recognition"]["omitted_identity"],folds)

    def test_skip_missing_inputs_and_insufficient_other_identities(self):
        manifest, embeddings, _ = fixture(challenge=True)
        config = {"minimum_similarity":.6,"margin":.08}
        for r in manifest["samples"]:
            if r["split"] == "validation" and r["label"] in ("Nova","Unknown"):
                embeddings[r["id"]] = None
        metrics = run(manifest,embeddings,config,"fixture",final=False)["validation"]
        self.assertIsNone(metrics["unknown_crop_rejection"])
        nova = metrics["omitted_identity"]["Nova"]
        self.assertIsNone(nova["rejection"])
        self.assertEqual((nova["support"],nova["usable"]),(1,0))
        for r in manifest["samples"]:
            if r["split"] == "train" and r["label"] not in ("Nova","Cosmo"):
                embeddings[r["id"]] = None
        folds = run(manifest,embeddings,config,"fixture",final=False)["validation"]["omitted_identity"]
        self.assertTrue(all(f["skipped"] and f["rejection"] is None for f in folds.values()))

    def test_omission_scores_do_not_depend_on_holdout(self):
        manifest, embeddings, _ = fixture()
        config = {"minimum_similarity":.6,"margin":.08}
        before = run(manifest,embeddings,config,"fixture")
        for r in manifest["samples"]:
            if r["split"] == "holdout":
                embeddings[r["id"]] = None
        after = run(manifest,embeddings,config,"fixture")
        self.assertEqual(before["validation"]["omitted_identity"],after["validation"]["omitted_identity"])
        self.assertNotIn("omitted_identity",after["holdout"])
