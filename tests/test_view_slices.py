from unittest import TestCase
from view_slices import classify, stratify


class SliceTest(TestCase):
    def test_boundaries(self):
        self.assertEqual(classify(dict(box=[1,1,4,5]),150),("narrow","bright"))
        self.assertEqual(classify(dict(box=[1,1,5,5]),None),("other","missing"))

    def test_wrong_claims_and_abstentions(self):
        rows = [dict(id="a",label="Unknown",split="train"),dict(id="b",label="Nova",split="train")]
        meta = [dict(box=[0,0,1,2])]*2
        calls = [dict(id="a",actual="Unknown",shown="Nova",separated=1,days=1,detail=0)]
        groups = stratify(rows,meta,[None,140],calls)
        self.assertEqual(groups["narrow"]["support"],{"Nova":1,"Unknown":1})
        self.assertEqual(groups["missing"]["claims"]["Nova"]["wrong"],1)
        self.assertEqual(groups["all"]["two_days"]["Nova"]["wrong"],0)
        with self.assertRaises(ValueError):
            stratify(rows,meta,[None,140],calls*2)
        rows[1]["split"]="holdout"
        with self.assertRaises(ValueError):
            stratify(rows,meta,[None,140],calls)
