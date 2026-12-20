import unittest

from handoff_replay import compare, measure
from tracking import Detection, Tracker


class HandoffTest(unittest.TestCase):
    def test_distinguish_ownership_and_recognition(self):
        counts = measure([[0,1,"Nova","Nova"],[1000,1,"Cosmo",None],
                          [1400,1,"Cosmo","Cosmo"],[1600,1,"Cosmo","Nova"],
                          [1800,2,"Cosmo",None],[2000,1,"Nova",None]])
        self.assertEqual(counts,dict(arrival=1,later=1,fragments=1,
                                     renamed_owner=1,renamed_same=1))

    def test_stationary_return(self):
        case = compare("",burst=0,missing=True)
        self.assertEqual(case["before"]["fragments"],2)
        self.assertEqual(case["after"]["fragments"],1)
        self.assertEqual(case["rows"][8][1],"3 → 1")
        for side in ("before","after"):
            self.assertEqual(case[side]["arrival"],1)
            self.assertEqual(case[side]["wrong_ms"],0)
            self.assertEqual(case[side]["renamed_same"],0)

    def test_continuing_motion(self):
        case = compare("",burst=0,missing=True,reverse=True,stride=50)
        self.assertEqual(case["before"]["fragments"],0)
        self.assertEqual(case["after"]["fragments"],1)
        self.assertEqual(case["after"]["arrival"],0)

    def test_reset_only_at_competing_arrival(self):
        for reset in (False,True):
            tracker = Tracker(arrival_margin=1.,reset_arrival_velocity=reset)
            def box(x):
                return Detection((x,0,x+100,100))
            tracker.step(0,0,[box(0)])
            tracker.step(0,1,[box(10)])
            self.assertEqual(tracker.tracks[1].velocity,(10,0))
            matches = tracker.step(0,2,[box(-30),box(70)])
            self.assertTrue(all(m.contested for m in matches))
            self.assertEqual(tracker.tracks[1].velocity,(0 if reset else 60,0))
