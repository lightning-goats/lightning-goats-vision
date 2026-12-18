from importlib.util import find_spec
from io import BytesIO
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from coat_probe import consensus, describe, evaluate, publish_comparison
from recognition import NAMES


@skipUnless(find_spec("numpy") and find_spec("PIL"),"Requires numerical image libraries")
class CoatTest(TestCase):
    def test_agreement_uses_unique_receipts_and_negative_veto(self):
        import numpy as np
        scores = np.array([[.9,.8,.7,.6,.5,-np.inf]])
        labels = np.array(["Nova"]*3 + ["Unknown","Newton","Nova"])
        sessions = np.array(list("aabcde"))
        def check(k):
            return consensus(scores,labels,sessions,["Nova"],k)[0]
        self.assertTrue(check(2))
        self.assertFalse(check(3))
        scores[0,3] = .7
        self.assertFalse(check(2))
        scores[0,3] = .91
        self.assertFalse(check(1))

    def test_reports_include_wrong_reference_and_never_claim_detection_recall(self):
        import numpy as np
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from dashboard import Store
        rows = [dict(day=d,session=str(d),split="train",label=n,id=str(d)+n)
                for d in (1,2) for n in NAMES]
        vectors = [dict(combined=np.eye(5)[(i+d)%5]) for d in (0,1) for i in range(5)]
        scores = evaluate(rows,vectors,Mock())
        pair = scores["combined"]["reviews"]
        self.assertEqual(pair["0"]["evaluation_set"],pair["3"]["evaluation_set"])
        self.assertEqual(pair["0"]["failure_count"],10)
        for row in pair["0"]["failures"]:
            self.assertNotEqual(row["crop_id"][0],row["reference_id"][0])
            self.assertEqual(row["reference_id"][1:],row["shown"])
        self.assertTrue(all(f["shown"]=="Abstain" for f in pair["3"]["failures"]))
        self.assertIsNone(pair["0"]["per_goat"]["Nova"]["detection_recall"])
        with TemporaryDirectory() as folder:
            store = Store(Path(folder)/"db")
            report = dict(scores=scores,revision="test",version="dataset",timestamp="test")
            before = len(store.experiments())
            publish_comparison(store,report)
            publish_comparison(store,report)
            self.assertEqual(len(store.experiments()),before+2)
            for method in ("backbone","fusion"):
                publish_comparison(store,report,method_id=method)
                runs = [r for r in store.experiments() if r["id"].startswith(method+"-") and r["revision"]=="test"]
                self.assertEqual(len(runs),2)
                self.assertTrue(all("backbone_probe.py" in r["recipe"] for r in runs))
            scores["combined"]["trials"][3]["wrong"] += 1
            with self.assertRaises(ValueError):
                publish_comparison(store,report)

    def test_mirror_and_normalization(self):
        import numpy as np
        from PIL import Image
        pixels = np.random.default_rng(7).integers(0,256,(64,64,3),dtype=np.uint8)
        def features(data):
            out = BytesIO()
            Image.fromarray(data).save(out,format="PNG")
            return describe(out.getvalue())
        original,flip = features(pixels),features(pixels[:,::-1])
        for key in ("texture","color","combined"):
            np.testing.assert_allclose(original[key],flip[key])
            self.assertAlmostEqual(np.linalg.norm(original[key]),1)
        self.assertFalse(np.allclose(original["grid"],flip["grid"]))

    def test_excludes_same_day_and_counts_false_claims(self):
        import numpy as np
        rows = [dict(day=d,session=str(d),split="train",label=n) for d in (1,2) for n in NAMES]
        vectors = [dict(grid=np.eye(5)[(i+d)%5]) for d in (0,1) for i in range(5)]
        result = evaluate(rows,vectors,Mock())["grid"]["trials"][0]
        self.assertEqual((result["correct"],result["wrong"]), (0,10))
        for v in vectors:
            v["grid"] = np.ones(5)
        self.assertEqual(evaluate(rows,vectors,Mock())["grid"]["trials"][0]["abstained"],10)
        rows[0]["split"]="validation"
        with self.assertRaises(ValueError):
            evaluate(rows,vectors,Mock())
