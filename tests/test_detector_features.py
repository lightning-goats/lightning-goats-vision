from importlib.util import find_spec
from unittest import TestCase, skipUnless

available = all(find_spec(name) for name in ("numpy","PIL","onnxruntime"))


@skipUnless(available,"Detector dependencies required")
class FeatureTests(TestCase):
    def test_letterbox_padding_clipping_and_empty(self):
        import numpy as np
        from detector_features import overlaps
        boxes = np.array([[160,230,480,410],[160,0,480,410],[0,0,640,100],[0,0,640,640]])
        padding = (0,140,640,360)
        scores = overlaps(boxes,padding,[[0,.5,.5,.5,.5],[0,.5,.5,1,1]])
        np.testing.assert_allclose(scores,[[1,2/3,0,.25],[.25,.375,0,1]])
        self.assertEqual(overlaps(boxes,padding,[]).shape,(0,4))

    def test_feature_order_and_wrong_head_rejected(self):
        import numpy as np
        from detector_features import unpack
        values = np.zeros((1,128,2,2))
        values[0,2] = [[1,2],[3,4]]
        matrix = np.zeros((3,128))
        matrix[0,2] = 2
        logits = np.zeros((1,4,3))
        logits[0,:,0] = [2,4,6,8]
        outputs = [None,np.zeros((1,4,4)),logits,values]
        heads = [(matrix,np.zeros(3))]
        _,features,levels,error = unpack(outputs,heads)
        self.assertEqual(features[:,2].tolist(),[1,2,3,4])
        self.assertEqual(levels.tolist(),[0]*4)
        self.assertEqual(error,0)
        for invalid in (3.5,float("nan")):
            logits[0,0,0] = invalid
            with self.assertRaisesRegex(ValueError,"mismatch"):
                unpack(outputs,heads)
