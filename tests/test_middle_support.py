import unittest
from middle_support import evidence,measure,replay


class MiddleTests(unittest.TestCase):
    def test_tie_and_negatives_limit_evidence(self):
        train=[dict(id=i,split="train",label=n,day=i,session=i//2)
               for i,n in enumerate(("Rowan","Rowan","Rowan","Unknown","Cosmo"))]
        out=evidence(train,[.93,.89,.85,.85,.8],"Rowan")
        self.assertEqual(out["sessions"],1)
        self.assertEqual(out["days"],2)
        self.assertAlmostEqual(out["lead"],.13)
        self.assertEqual(out["rival"]["id"],4)
        train[0]["split"]="validation"
        with self.assertRaises(ValueError):
            evidence(train,[.93,.89,.85,.85,.8],"Rowan")

    def test_filter_without_promoting(self):
        p=dict(ridge=["Rowan"],agreement=None,daily=["Rowan"])
        counts=measure([dict(pred=p,label="Rowan",support=dict(switches=0,failed=1)),
                        dict(pred=p,label="Cosmo",support=dict(switches=1,failed=2))])
        self.assertEqual(counts["ridge_original"]["false_rowan"],1)
        self.assertEqual(counts["daily_switches"]["rowan"],1)
        self.assertEqual(counts["ridge_switches"]["wrong"],0)
        self.assertNotIn("agreement_original",counts)
        self.assertNotIn("ridge_failed",counts)

    def test_held_out_and_replay_integrity(self):
        import numpy as np
        from coat_ridge import folds
        rows=[dict(id=i,split="train",label=("Nova","Rowan")[i%2],day=i//2,session=i,related_group=i)
              for i in range(8)]
        matrix=np.eye(2)[np.arange(8)%2]
        marks=[set()]*8
        prior=folds(rows,matrix,marks,lambda:None)
        cases=replay(rows,matrix,marks,prior,lambda:None)
        for c in cases:
            self.assertNotEqual(c["day"],c["own"]["day"])
            self.assertNotEqual(c["day"],c["rival"]["day"])
        prior["predictions"][0]["ridge"]=None
        with self.assertRaises(ValueError):
            replay(rows,matrix,marks,prior,lambda:None)

    def test_dashboard_rejects_ineligible_reference(self):
        from middle_review import panels
        rows=[dict(id=i,day=i//2,session=i,related_group=i,split="train",label=("Rowan","Nova")[i%2])
              for i in range(4)]
        cases=[dict(**r,pred=dict(ridge=None,retrieval=None),own=rows[i^2],rival=rows[i^3],
                    lead=.1,sessions=1,days=1) for i,r in enumerate(rows)]
        args=rows,dict(cases=cases),dict(scores={i:{} for i in range(4)})
        self.assertEqual(len(panels(*args)),4)
        cases[0]["own"]=rows[0]
        with self.assertRaises(ValueError):
            panels(*args)
