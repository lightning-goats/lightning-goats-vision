from unittest import TestCase
from unittest.mock import Mock, patch

from day_calibration import screen
from recognition import NAMES, digest, train
from reviewed_dataset import FEATURE_VERSION


class DayTest(TestCase):
    def setUp(self):
        samples = []
        self.vectors = {}
        for i,split in enumerate(("train","train","validation","holdout")):
            day = f"2026-12-0{i+1}"
            for j,label in enumerate((*NAMES,"Unknown")):
                key = digest([day,label])
                samples.append(dict(id=key,split=split,day=day,label=label,session=day,related_group=key))
                if split == "train":
                    self.vectors[key] = [int(x==j%5) for x in range(5)]
        m = dict(schema=1,embedding_revision=FEATURE_VERSION,synthetic=True,samples=samples)
        self.m = m | {"dataset_version":digest(m)}
        self.audit = dict(dataset_version=digest(m),embedding_digest=digest(self.vectors),
                          final=False,counts={"cross_split":0})

    def test_disjoint_days_and_negative_claims(self):
        with patch("day_calibration.train",wraps=train) as fit:
            report = screen(self.m,self.vectors,self.audit,Mock())
        self.assertEqual(len(fit.call_args_list),2)
        for day,call in zip(report["folds"],fit.call_args_list):
            self.assertTrue(all(s["day"] != day and s["split"]=="train" for s,v in call.args[0]))
        for row in report["results"]:
            self.assertEqual((row["correct"],row["wrong"],row["rejected"]), (10,2,0))
            self.assertEqual(row["by_name"]["Cosmo"]["false_claims"],2)

    def test_reject_mismatch_and_stop(self):
        for change in ({"final":True},{"counts":{"cross_split":1}},{"embedding_digest":"x"}):
            with self.assertRaises(ValueError):
                screen(self.m,self.vectors,self.audit | change,Mock())
        with self.assertRaises(InterruptedError):
            screen(self.m,self.vectors,self.audit,Mock(side_effect=InterruptedError))

    def test_missing_identity(self):
        self.vectors[self.m["samples"][0]["id"]] = None
        self.audit["embedding_digest"] = digest(self.vectors)
        with self.assertRaisesRegex(ValueError,"five"):
            screen(self.m,self.vectors,self.audit,Mock())
