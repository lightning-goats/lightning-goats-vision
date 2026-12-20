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

    def test_color_context_and_equal_brightness(self):
        from io import BytesIO
        from PIL import Image
        from paired_coat import color
        import numpy as np
        def feature(rgb):
            image=Image.new("RGB",(64,64),(25,25,25))
            image.paste(rgb,(20,20,44,44))
            out=BytesIO()
            image.save(out,format="PNG")
            return color(out.getvalue())
        brown=feature((150,95,55))
        gray=feature((100,100,100))
        self.assertEqual(len(brown),192)
        self.assertAlmostEqual(np.linalg.norm(brown),1.)
        self.assertFalse(np.array_equal(brown,gray))

    def test_correct_pair_order_is_not_sufficient_to_reject(self):
        from paired_coat import metrics
        rows=[dict(id=n,label=n,split="train",session="a",captured_utc="same") for n in ("Cosmo","Nova")]
        stats=metrics(rows,[.1,.8],["Nova","Nova"],{"agreement":{"Cosmo"}})
        self.assertEqual(stats,dict(ordered=1,pairs=1,correct=1,wrong=1,transfers={"agreement":1}))
