import unittest

from assisted_trial import NAMES, arms, score, totals


class AssistedTrialTest(unittest.TestCase):
    def setUp(self):
        self.gallery = [dict(id=n,day="base",label=n,split="train") for n in NAMES]
        self.gallery.extend([dict(id="a",day="masked",label="Dexter",split="train",session="s"),
                             dict(id="b",day="masked",label="Rowan",split="train",session="t")])
        self.record = dict(dataset="v",day="masked",votes={"a":"Cosmo","b":None})

    def test_same_rows_and_no_verified_fallback(self):
        variants = arms(self.gallery,self.record,"v")
        self.assertEqual(variants["base"][1],list(range(5)))
        self.assertEqual(variants["assisted"][1],variants["matched"][1])
        self.assertEqual(variants["assisted"][1],list(range(6)))
        self.assertEqual(variants["assisted"][0][-1]["label"],"Cosmo")
        self.assertEqual(variants["matched"][0][-1]["label"],"Dexter")
        self.assertEqual(self.gallery[-2]["label"],"Dexter")
        self.assertEqual(variants["full"][0],self.gallery)
        self.assertEqual(totals(score(self.gallery[-2:],["Cosmo",None])),
                         dict(correct=0,wrong=1,withheld=1))

    def test_reject_unbound_votes(self):
        for patch in (dict(dataset="other"),dict(day="missing"),dict(votes={"a":"Cosmo"}),
                      dict(votes={"a":"Bogus","b":None}),dict(votes=dict(self.record["votes"],x=None))):
            with self.assertRaises(ValueError):
                arms(self.gallery,self.record|patch,"v")
        self.gallery[-1]["split"] = "holdout"
        with self.assertRaises(ValueError):
            arms(self.gallery,self.record,"v")
