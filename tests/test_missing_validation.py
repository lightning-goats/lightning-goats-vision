import unittest

from missing_validation import score


def row(key,name,x,canonical=None):
    box = [x,10,x+30,40]
    return dict(id=key,label=name,canonical=canonical or key,split="validation",session=1,
                provenance=dict(box=box,crop_box=box,frame_size=[200,200],session=1,captured_utc="t"))


class MissingTest(unittest.TestCase):
    def test_remove_all_duplicates(self):
        rows = [row("a","Nova",10),row("b","Nova",10,"a"),row("c","Cosmo",60)]
        p = [{"ridge":("Nova",)}]*3
        r = score(rows,p,"ridge")
        self.assertEqual(len(r["missing"]),2)
        self.assertEqual(r["missing"][0]["remaining"],1)
        self.assertEqual(r["missing"][0]["false"],["c"])

    def test_hidden_conflict(self):
        r = score([row("a","Nova",10),row("c","Cosmo",60)],[{"ridge":("Nova",)}]*2,"ridge")
        self.assertEqual(r["decisions"],[None,None])
        self.assertEqual(r["missing"][0]["changes"],
                         [dict(id="c",actual="Cosmo",before=None,after="Nova")])

    def test_recompute_overlap(self):
        r = score([row("a","Nova",10),row("c","Cosmo",20)],
                  [{"daily":None},{"daily":("Cosmo",)}],"daily")
        self.assertEqual(r["decisions"],[None,None])
        self.assertEqual(r["missing"][0]["changes"][0]["after"],"Cosmo")

    def test_reject_holdout(self):
        with self.assertRaises(ValueError):
            score([dict(row("a","Nova",10),split="holdout")],[{"ridge":None}],"ridge")

    def test_example_requires_same_session(self):
        from missing_examples import validation_cases
        from arrival_identity import METHODS
        rows = [row("a","Nova",10),row("c","Cosmo",60)]
        results = {m:score(rows,[{m:("Nova",)}]*2,m) for m in METHODS}
        cases = validation_cases(results,rows)
        self.assertEqual(len(cases),1)
        self.assertEqual(cases[0]["methods"],list(METHODS))
        rows[1]["session"] = 2
        with self.assertRaises(ValueError):
            validation_cases(results,rows)

    def test_extra_check_cannot_release_a_conflict(self):
        rows = [row("a","Nova",10),row("c","Cosmo",60)]
        p = [{"ridge":("Nova",)}]*2
        r = score(rows,p,"ridge",allow=[True,False])
        self.assertEqual(r["decisions"],[None,None])
        self.assertEqual(r["missing"][0]["false"],[])
        self.assertEqual(r["missing"][1]["changes"][0]["after"],"Nova")
