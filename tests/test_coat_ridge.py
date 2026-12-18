from importlib.util import find_spec
from unittest import TestCase,skipUnless
from unittest.mock import Mock

from coat_ridge import evaluate,folds,predict
from recognition import NAMES


@skipUnless(find_spec("numpy"),"NumPy required")
class RidgeTests(TestCase):
    def setUp(self):
        import numpy as np
        self.samples = [dict(split="train",day=str(day),label=name,id=str(5*day+i),
                             session=str(day),related_group=str(5*day+i))
                        for day in range(4) for i,name in enumerate(NAMES)]
        self.x = np.tile(np.eye(5),(4,1))
        self.marks = [set() for _ in self.samples]

    def test_separable_and_unknown_refit(self):
        base, reports = evaluate(self.samples,self.x,self.marks,lambda:None)
        self.assertEqual(len(base["models"]),4)
        for method,metrics in reports.items():
            self.assertEqual(metrics["failure_count"],0,method)
            for row in metrics["omitted_identity"].values():
                self.assertEqual(row["rejected"],4)
                self.assertEqual(row["known_correct"],16)

    def test_fold_excludes_day_and_related_recordings(self):
        self.samples[6]["related_group"] = self.samples[1]["related_group"]
        baseline = folds(self.samples,self.x,self.marks,lambda:None)
        self.samples[1]["label"] = NAMES[0]
        self.x[6] *= .9
        changed = folds(self.samples,self.x,self.marks,lambda:None)
        self.assertEqual(changed["models"]["0"],baseline["models"]["0"])
        self.assertEqual(changed["predictions"][0],baseline["predictions"][0])
        self.assertNotEqual(changed["models"]["2"],baseline["models"]["2"])

    def test_geometry_and_nonfinite(self):
        _,rows = predict(self.samples,self.x,self.x[:2],[{"covered"},{"shape"}])
        self.assertTrue(all(all(v is None for v in r.values()) for r in rows))
        self.x[0,0]=float("nan")
        with self.assertRaises(ValueError):
            predict(self.samples,self.x,self.x[:1],[set()])

    def test_holdout_and_pause(self):
        with self.assertRaisesRegex(RuntimeError,"paused"):
            folds(self.samples,self.x,self.marks,Mock(side_effect=RuntimeError("paused")))
        self.samples[0]["split"]="holdout"
        with self.assertRaises(ValueError):
            folds(self.samples,self.x,self.marks,lambda:None)
