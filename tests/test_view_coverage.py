from unittest import TestCase

from view_coverage import coverage


class ViewCoverageTest(TestCase):
    def setUp(self):
        self.rows = [dict(id=str(i), canonical=str(i), split="validation", label=name,
                          provenance=dict(captured_utc=str(i)))
                     for i,name in enumerate(["Nova","Nova","Nova","Newton","Newton","Not a goat"])]
        self.rows[4]["canonical"] = "3"
        self.decisions = ["Nova",None,"Nova",None,"Newton","Nova"]

    def test_chains_duplicates_and_different_identities(self):
        result = coverage(self.rows,self.decisions,[(0,1),(1,2),(2,3),(4,5)])
        self.assertEqual(result["groups"],2)
        self.assertEqual(result["any_hit"],2)
        self.assertEqual(result["all_hit"],1)
        self.assertEqual(result["cases"][0]["hits"],2)
        self.assertEqual(result["cases"][1]["items"][0]["calls"],["Newton"])

    def test_inconsistent_targets_and_unreserved_inputs(self):
        with self.assertRaises(ValueError):
            coverage(self.rows,self.decisions,[(0,6)])
        self.rows[4]["label"] = "Nova"
        with self.assertRaises(ValueError):
            coverage(self.rows,self.decisions,[])
        self.rows[4]["label"] = "Newton"
        self.rows[1]["split"] = "holdout"
        with self.assertRaises(ValueError):
            coverage(self.rows,self.decisions,[])
