import unittest
from tile_risk import risk,impact,BOXES,TILES
from whole_tile import fills,filtered
from view_evidence import Candidate,export


class TileRiskTests(unittest.TestCase):
    def test_exact_integer_set(self):
        self.assertEqual(len(set(BOXES)),324)
        self.assertTrue(all(any(fills(b,t) for t in TILES) for b in BOXES))
        self.assertEqual(risk((428,241,1279,718)),1)
        self.assertLess(risk((0,0,100,200)),.5)
        with self.assertRaises(ValueError):
            risk((0,0,1281,720))

    def test_genuine_closeup_can_be_lost(self):
        tile=Candidate(TILES[-1],.9,4)
        groups=[[],[],[],[],[tile]]
        totals=impact([tile.box],export([tile]),export(filtered(groups)))
        self.assertEqual(totals["lost"],1)
        self.assertEqual(totals["clear_lost"],1)
        full=Candidate(tile.box,.8,0)
        groups[0]=[full]
        self.assertEqual(filtered(groups),[full])

    def test_replacement_changes_target_even_with_same_hits(self):
        a,b=[dict(box=[x,0,x+40,40]) for x in (0,80)]
        stats=impact([a["box"],b["box"]],[a],[b])
        self.assertEqual((stats["lost"],stats["gained"]),(1,1))
