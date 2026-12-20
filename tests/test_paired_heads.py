import unittest
from paired_heads import folds


class HeadPairTests(unittest.TestCase):
    def test_no_heldout_head_leakage(self):
        import numpy as np
        rows=[dict(id=str(2*d+j),day=d,session=d,related_group=d,captured_utc=d,split="train",label=n)
              for d in range(4) for j,n in enumerate(("Cosmo","Nova"))]
        boxes={r["id"]:[0,0,5,5] for r in rows}
        manual={i:np.array([i%2+.05*i]) for i in range(8)}
        auto=manual.copy()
        a=folds(rows,boxes,manual,auto,lambda:None)
        manual[0]=np.array([7.])
        b=folds(rows,boxes,manual,auto,lambda:None)
        self.assertEqual(a["models"][0],b["models"][0])
        self.assertEqual(a["scores"][0]["auto"],b["scores"][0]["auto"])
        self.assertNotEqual(a["models"][1],b["models"][1])
        boxes["0"]=None
        del manual[0]
        c=folds(rows,boxes,manual,auto,lambda:None)
        self.assertEqual(c["models"][1]["pairs"],2)
        self.assertIsNone(c["scores"][0]["manual"])
