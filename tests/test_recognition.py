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
