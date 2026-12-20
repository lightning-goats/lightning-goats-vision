import unittest

import numpy as np

from daily_markings import marking


class MarkingTest(unittest.TestCase):
    def test_dark_surround(self):
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb[20:23, 20:23] = 200
        self.assertEqual(marking(rgb), 9)
        rgb[20:23, 20:23, 2] = 120
        self.assertEqual(marking(rgb), 0)

    def test_wall_and_border(self):
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb[:, 32:] = 255
        rgb[1:4, 10:13] = 255
        self.assertEqual(marking(rgb), 0)

    def test_dimensions(self):
        with self.assertRaises(ValueError):
            marking(np.zeros((64, 64)))
