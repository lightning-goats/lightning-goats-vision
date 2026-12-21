from unittest import TestCase,skipUnless
from importlib.util import find_spec

from door_audit import variants,coat_features


@skipUnless(find_spec("numpy"),"Optional numerical stack")
class DoorTest(TestCase):
    def test_mask_eliminates_excluded_neighbors(self):
        import numpy as np
        image=np.random.default_rng(4).integers(0,256,(48,48,3)).astype(float)
        bounds=([[0,7],[47,7]],[[0,41],[47,41]])
        a,n=variants(image,*bounds)
        np.testing.assert_array_equal(a["original"],coat_features(image)["combined"])
        self.assertEqual(n["both_removed"],14*48)
        image[:,:7]=0
        image[:,41:]=255
        b,_=variants(image,*bounds)
        np.testing.assert_array_equal(a["both_removed"],b["both_removed"])
        self.assertFalse(np.array_equal(a["original"],b["original"]))
        np.testing.assert_array_equal(a["color_only"][144:],a["original"][144:])
        np.testing.assert_array_equal(a["texture_only"][:144],a["original"][:144])

    def test_empty_or_crossed_regions(self):
        import numpy as np
        grid=np.zeros((48,48,3))
        for right in (0,4,10):
            with self.assertRaises(ValueError):
                variants(grid,[[0,4],[47,4]],[[0,right],[47,right]])
