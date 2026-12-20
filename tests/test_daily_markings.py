import unittest

from importlib.util import find_spec

from daily_markings import marking


@unittest.skipUnless(find_spec("numpy"), "NumPy required")
class MarkingTest(unittest.TestCase):
    def test_dark_surround(self):
        import numpy as np
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb[20:23, 20:23] = 200
        self.assertEqual(marking(rgb), 9)
        rgb[20:23, 20:23, 2] = 120
        self.assertEqual(marking(rgb), 0)

    def test_wall_and_border(self):
        import numpy as np
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb[:, 32:] = 255
        rgb[1:4, 10:13] = 255
        self.assertEqual(marking(rgb), 0)

    def test_dimensions(self):
        import numpy as np
        with self.assertRaises(ValueError):
            marking(np.zeros((64, 64)))


class BoxTest(unittest.TestCase):
    def test_box_bounds(self):
        from daily_markings import head_box
        self.assertEqual(head_box([0, 1, 5, 9], 5, 9), (0, 1, 5, 9))
        for box in ([0, 1, 6, 9], [0, 1, 0, 9], [False, 1, 4, 5], None):
            with self.assertRaises(ValueError):
                head_box(box, 5, 9)
