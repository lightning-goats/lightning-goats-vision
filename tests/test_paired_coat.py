import unittest
from paired_coat import pairs,fit,crossday


class PairTest(unittest.TestCase):
    def test_independent_query_and_orientation(self):
        import numpy as np
        x=np.array([[0.],[1.],[.1],[.9]])
        k,s=fit(x,x)
        self.assertLess(s[0],0)
        self.assertGreater(s[1],0)
        key,q=fit(x,x[1:2])
        self.assertEqual(key,k)
        self.assertAlmostEqual(q[0],s[1])
        _,flip=fit(x[[1,0,3,2]],x)
        np.testing.assert_allclose(s,-flip)

    def test_hold_out_entire_related_pair(self):
        import numpy as np
        rows=[dict(day=i,session=i,related_group=i,captured_utc=i,split="train",label=n)
              for i in range(4) for n in ("Cosmo","Nova")]
        rows[0]["related_group"]=1
        m,_=crossday(rows,np.arange(8.).reshape(8,1),lambda:None)
        self.assertEqual(m[1]["pairs"],2)
        self.assertEqual(m[2]["pairs"],3)
        rows[-1]["split"]="holdout"
        with self.assertRaises(ValueError):
            pairs(rows)
