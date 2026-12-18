from unittest import TestCase
from unittest.mock import Mock, patch

from day_calibration import screen, diagnostic_margin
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

    def test_clean_gain_precedes_f1_and_ties_use_stricter_margin(self):
        def row(margin, correct, wrong):
            return dict(margin=margin, correct=5*correct, wrong=5*wrong,
                        by_name={n:dict(correct=correct,false_claims=wrong) for n in NAMES})
        support = dict.fromkeys(NAMES,10)
        rows = [row(.1,1,0), row(.05,9,1), row(.01,9,1)]
        self.assertEqual(diagnostic_margin(rows,support),.05)
        rows.append(row(.005,2,0))
        self.assertEqual(diagnostic_margin(rows,support),.005)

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
