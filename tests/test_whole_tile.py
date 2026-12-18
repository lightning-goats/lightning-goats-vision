import unittest
from regions import suppress
from view_evidence import Candidate
from whole_tile import compare, fills


class WholeTileTest(unittest.TestCase):
    def test_requires_all_four_edges_inside(self):
        bounds = [426,240,1280,720]
        self.assertTrue(fills([428,241,1278,720],bounds))
        for box in ([429,240,1280,720],[426,240,1280,710],[425,240,1280,720]):
            self.assertFalse(fills(box,bounds))

    def test_full_view_and_changed_suppression(self):
        tile = Candidate((426,240,1280,720),.9,4)
        alternative = Candidate((505,300,1230,685),.7,0)
        groups = [[alternative],[],[],[],[tile]]
        removed,added = compare(groups,suppress([tile,alternative]))
        self.assertEqual(removed,{tile.box})
        self.assertEqual(added,{alternative.box})
        groups[0] = [Candidate(tile.box,.8,0)]
        self.assertEqual(compare(groups,[tile]),(set(),set()))
