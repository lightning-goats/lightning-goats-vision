import unittest
from herd_pairs import accepts,contrasts,NAMES,pairs


class HerdPairTests(unittest.TestCase):
    def test_no_query_date_and_no_related_session(self):
        import numpy as np
        rows=[dict(label=n,split="train",session=d,related_group=d,day=d,captured_utc=d,id=5*d+i)
              for d in range(4) for i,n in enumerate(NAMES)]
        rows[0]["related_group"]=1
        matrix=np.tile(np.eye(5),(4,1))
        models,tables=contrasts(rows,matrix,lambda:None)
        self.assertEqual(len(models[0]),10)
        self.assertEqual({m["pairs"] for m in models[0].values()},{2})
        for r,t in zip(rows,tables):
            self.assertTrue(accepts([r["label"]],t))
        matrix[:5]=0
        self.assertEqual(contrasts(rows,matrix,lambda:None)[0][0],models[0])

    def test_missing_identity_never_votes(self):
        t={"Rowan":{n:1 for n in NAMES if n!="Rowan"}}
        t["Rowan"]["Nova"]=0.
        self.assertFalse(accepts(["Rowan"],t))
        self.assertTrue(accepts(["Rowan"],t,"Nova"))
        with self.assertRaises(ValueError):
            accepts(["Rowan"],t,"Rowan")
        del t["Rowan"]["Cosmo"]
        with self.assertRaises(ValueError):
            accepts(["Rowan"],t,"Nova")

    def test_no_mixed_frame_or_validation(self):
        r=dict(session=1,captured_utc=1,split="train",label="Cosmo")
        rows=[r,dict(r,captured_utc=2,label="Nova")]
        self.assertFalse(any(m for _,_,m in pairs(rows,[0,1])))
        rows[1]["split"]="validation"
        with self.assertRaises(ValueError):
            list(pairs(rows,[0,1]))
