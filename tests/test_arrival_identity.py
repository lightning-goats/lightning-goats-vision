import unittest

from arrival_identity import METHODS, replay, select


class IdentityReplayTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=k,label=name,day=day,session=session,related_group=session,split="train")
                     for k,name,day,session in (("a","Nova",1,1),("b","Nova",1,2),
                        ("c","Rowan",1,2),("d","Nova",2,3),("e","Rowan",2,4))]
        self.predictions = [dict.fromkeys(METHODS,p) for p in
                            (None,("Nova","d",.4),("Rowan","e",.5),None,None)]
        self.groups = [dict(prior="a",target="b",choices=["b","c"],winner="c")]
        self.vectors = {k:(v,)*27 for k,v in zip("abc",[.1,.23,.12])}

    def run_case(self):
        return replay(self.groups,self.rows,self.vectors,self.predictions,lambda:None)["stats"]

    def test_disagreement(self):
        stats = self.run_case()
        self.assertEqual(stats["daily_handoff"],{"present_correct_peer":1,"missing_correct_peer":1})
        self.assertEqual(stats["daily_identity"],{"correct":1,"rejected":1})
        self.assertEqual(stats["daily_both"],{"held":1,"rejected":1})

    def test_competitor_disappears(self):
        self.predictions[2]["ridge"] = ("Nova","d",.5)
        stats = self.run_case()
        self.assertEqual(stats["ridge_both"],{"held":1,"false":1})
        self.assertEqual(stats["ridge_handoff"],{"present_agree":1,"missing_agree":1})

    def test_no_evidence(self):
        self.predictions[2]["ridge"] = None
        self.assertEqual(self.run_case()["ridge_handoff"],{"present_silent":1,"missing_silent":1})
        self.assertEqual(select("Nova",{"b":None},["b"],"b"),{"identity":None,"both":None})

    def test_forbid_related_or_holdout(self):
        self.predictions[1]["ridge"] = ("Nova","a",.5)
        with self.assertRaises(ValueError):
            self.run_case()
        self.predictions[1]["ridge"] = None
        self.rows[2]["split"] = "holdout"
        with self.assertRaises(ValueError):
            self.run_case()
