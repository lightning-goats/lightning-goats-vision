import unittest
from coat_ridge import sample_weights
from balanced_coat import summary


class BalanceTest(unittest.TestCase):
    def test_equal_mass_in_fit_only(self):
        data = [dict(label=n,day=d,split="train") for n,d in (
            ("Nova",1),("Nova",1),("Nova",2),("Rowan",1),("Unknown",1))]
        self.assertEqual(sample_weights(data,"none"),[1.]*5)
        self.assertEqual(sample_weights(data,"goat"),[2/3,2/3,2/3,2,1])
        self.assertEqual(sample_weights(data,"goat-day"),[.5,.5,1,2,1])
        data[1]["split"]="holdout"
        with self.assertRaises(ValueError):
            sample_weights(data,"goat-day")

    def test_count_false_claims_separately(self):
        result = summary([dict(label=n) for n in ("Rowan","Dexter","Unknown","Nova")],
                         [dict(ridge=(n,)) for n in ("Dexter","Dexter","Dexter","Nova")],"ridge")
        self.assertEqual(result["Rowan"]["wrong"],1)
        self.assertEqual(result["Dexter"]["false"],2)
        self.assertEqual(result["Dexter"]["correct"],1)

    def test_matched_comparison(self):
        from balance_comparison import entries
        from coat_ridge import CONFIG
        from recognition import digest
        gallery = [dict(id="x",label="Rowan",session="one",day="first",split="train")]
        def report(omit, geometry="g"):
            empty = dict(retrieval=None,ridge=None,agreement=None,daily=None)
            trial = dict(predictions=[empty],models={"first":"m"})
            data = dict(selection=digest(gallery),config=CONFIG,version="test",geometry=geometry,
                        revision="r",feature_sha256="f",timestamp="test",omitted=omit,
                        results={name:trial for name in ("none","goat","goat-day")})
            return data|dict(checksum=digest(data))
        rows = list(entries(gallery,[report(None),report("Rowan")]))
        self.assertEqual(len(rows),6)
        for row in rows:
            self.assertEqual(set(row["recognition"]["omitted_identity"]),{"Rowan"})
        for other in (report(None),report("Rowan","changed"),report("Dexter")|dict(checksum="bad")):
            with self.assertRaises(ValueError):
                list(entries(gallery,[report(None),other]))
