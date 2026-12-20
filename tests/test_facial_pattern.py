import unittest
from facial_pattern import features


class PatternTests(unittest.TestCase):
    def test_flip_and_placement(self):
        import numpy as np
        image=np.zeros((48,48,3),np.uint8)
        image[12:18,16:20]=200
        a=features(image)
        b=features(image[:,::-1])
        c=features(np.roll(image,12,axis=0))
        for k in a:
            np.testing.assert_allclose(a[k],b[k])
        np.testing.assert_allclose(a["pooled"],c["pooled"])
        self.assertFalse(np.array_equal(a["spatial"],c["spatial"]))

    def test_no_wrap_or_unsigned_subtraction(self):
        import numpy as np
        x=np.full((48,48,3),240,np.uint8)
        x[:,:24]=0
        self.assertFalse(features(x)["spatial"].any())
        x[:,8:10]=255
        self.assertTrue(features(x)["pooled"].any())
        with self.assertRaises(ValueError):
            features(x[:24])
