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

    def test_different_control_samples_are_rejected(self):
        from paired_head_review import compare
        rows=[dict(id=str(i),label=n,day="d",session="s",captured_utc="t",split="train")
              for i,n in enumerate(("Cosmo","Nova"))]
        boxes={r["id"]:[0,0,10,10] for r in rows}
        loc=dict(location=dict(predictions=[dict(id=k,box=v,day="d",iou=1.,method="mined")
                                             for k,v in boxes.items()]))
        heads=dict(ids=list(boxes),pairs=[[0,1]],scores=[dict(auto=.2,manual=.1)]*2)
        whole=heads|dict(scores=[dict(auto=.3)]*2)
        cases=compare(rows,boxes,loc,heads,whole,{"0"})
        self.assertEqual(cases[0]["scores"],dict(auto=.2,manual=.1,whole=.3))
        with self.assertRaises(ValueError):
            compare(rows,boxes,loc,heads,whole|dict(pairs=[]),{"0"})
