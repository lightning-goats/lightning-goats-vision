from unittest import TestCase

from arrival_replay import pair
from tracking import Detection, Tracker, contested


class ArrivalTest(TestCase):
    def test_tie_near_tie_and_infeasible(self):
        costs = [[.3,1.],[.32,1.],[1.,.1],[.7,1.],[1.,1.]]
        assignment = (0,None,1,None,None)
        self.assertEqual(contested(costs,assignment,.1),{0,1})
        self.assertEqual(contested(costs,assignment,1.),{0,1,3})
        self.assertEqual(contested([[.2],[.2]],(None,0),.1),{0,1})
        with self.assertRaises(ValueError):
            Tracker(arrival_margin=1.01)

    def test_no_motion_changes_or_unrelated_holds(self):
        before, after = Tracker(), Tracker(arrival_margin=.1)
        for tick,xs in enumerate(([100,500],[100,500],[50,150,500],[50,150,500])):
            detections = [Detection((x-50,0,x+50,100)) for x in xs]
            a = before.step(0,tick,detections)
            b = after.step(0,tick,detections)
            self.assertEqual([m.track for m in a],[m.track for m in b])
            self.assertEqual(before.tracks,after.tracks)
            if tick==2:
                self.assertEqual([m.obstructed for m in b],[True,True,False])
        self.assertFalse(any(m.obstructed for m in after.step(1,0,detections)))

    def test_fresh_evidence_both_orders_and_sustained_errors(self):
        for method in ("motion","overlap","appearance"):
            for reverse in (False, True):
                r = pair("",reverse=reverse,method=method)
                self.assertEqual(r["before"]["wrong_ms"],0 if reverse else 200)
                self.assertEqual(r["after"]["wrong_ms"],0)
                self.assertTrue(all(not after for ms,_,_,_,after in r["rows"] if 1000<=ms<1600))
                self.assertEqual(r["after"]["duplicates"],0)
        self.assertEqual(pair("",offset=-15)["after"]["wrong_ms"],200)
        self.assertEqual(pair("",offset=-15,margin=1.)["after"]["wrong_ms"],0)
        self.assertGreater(pair("",burst=5,margin=1.)["after"]["wrong_ms"],0)
