import unittest
import numpy as np

from head_kernel import audit, distances, kernel_fit, training_examples


class HeadKernelTest(unittest.TestCase):
    def test_fit(self):
        x = np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
        y = np.array([1.,0.,0.,1.])
        scale,w,b = kernel_fit(x,y)
        np.testing.assert_array_equal(np.exp(-distances(x,x)/scale)@w+b>.5,y)
        self.assertAlmostEqual(w.sum(),0)
        with self.assertRaises(ValueError):
            kernel_fit(x,np.ones(4))

    def test_sampling(self):
        x = np.arange(6.).reshape(-1,1)
        a,y = training_examples([(x,np.array([0,.7,.8,.4,0,0]))],np.ones(1),0.)
        self.assertEqual(a.ravel().tolist(),[2,0,4,5])
        self.assertEqual(y.tolist(),[1,0,0,0])

    def test_strata(self):
        rows = [dict(id=i,label="Nova") for i in range(3)]
        predictions = [dict(id=i,visible=i!=2,iou=.5 if i==0 else 0.,score=.85)
                       for i in range(3)]
        result = audit(rows,{0:[0,0,39,38],1:[0,0,40,35],2:None},{0:"LUS"},predictions)
        self.assertEqual(result["small"]["accepted_hit"],1)
        self.assertEqual(result["medium"]["miss"],1)
        self.assertEqual(result["2:S"]["hit"],1)
        self.assertEqual(result["Nova"]["accepted_unclear"],1)
        with self.assertRaises(ValueError):
            audit(rows,{}, {},predictions[1:])

    def test_agreement_can_be_wrong(self):
        from locator_comparison import agreement
        p = dict(id="one",box=(0,0,10,10),score=.9,iou=0.,visible=False)
        q = dict(p,box=(1,0,11,10),score=.7)
        self.assertEqual(agreement([p],[q])[0],dict(total=1,hits=0,unclear=1))
        self.assertEqual(agreement([p],[q],threshold=.8)[0]["total"],0)
        self.assertEqual(agreement([p],[dict(q,box=(11,0,21,10))])[0]["total"],0)
