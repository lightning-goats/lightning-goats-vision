from itertools import permutations
import unittest

from tracking import MAX_ANIMALS, Detection, Tracker, assignment
from tracking_replay import compare


class TrackingTest(unittest.TestCase):
    def test_global_matching_and_unmatched(self):
        self.assertEqual(assignment([[.1,.2],[.15,1]]), (1,0))
        self.assertEqual(assignment([[1,1],[.4,.2]]), (None,1))
        self.assertEqual(assignment([[],[]]), (None,None))

    def test_reordered_detections_and_reset(self):
        for order in permutations(range(3)):
            tracker = Tracker()
            observations = [Detection((x,0,x+50,50)) for x in (0,80,160)]
            ids = tracker.step("first",0,observations)
            self.assertEqual(tracker.step("first",1,[observations[i] for i in order]),
                             [ids[i] for i in order])
            restarted = tracker.step("new",0,observations)
            self.assertTrue(set(ids).isdisjoint(restarted))
            self.assertTrue(set(restarted).isdisjoint(tracker.step("new",3,observations)))

    def test_overlap_overload_and_expiry(self):
        tracker = Tracker()
        a = Detection((0,0,50,50))
        b = Detection((20,0,70,50))
        self.assertTrue(all(item.obstructed for item in tracker.step(0,0,[a,b])))
        many = tracker.step(0,1,[a]*(MAX_ANIMALS+1))
        self.assertTrue(all(item.obstructed for item in many))
        self.assertEqual(len({item.track for item in many}), len(many))
        self.assertFalse(tracker.tracks)
        first, = tracker.step(0,2,[a])
        for t in range(3,6):
            tracker.step(0,t,[])
        later, = tracker.step(0,6,[a])
        self.assertNotEqual(first.track, later.track)
        with self.assertRaises(ValueError):
            tracker.step(0,7,[Detection((0,0,float("nan"),50))])

    def test_swaps_and_hidden_names_are_counted_separately(self):
        results = compare()
        self.assertEqual(results["cross"]["motion"]["association_changes"], 0)
        self.assertEqual(results["cross"]["motion"]["reacquire_ms"], [800,800])
        self.assertGreater(results["cross"]["overlap"]["association_changes"], 0)
        self.assertGreater(results["turn-back"]["motion"]["association_changes"], 0)
        self.assertEqual(results["brief-loss"]["motion"]["association_changes"], 0)
        for case in results.values():
            for record in case.values():
                self.assertEqual(record["duplicates"], 0)
                self.assertEqual(record["wrong_ms"], 0)
                self.assertGreater(record["unnamed_ms"], 0)
                self.assertLess(record["unnamed_ms"], record["visible"] * 200)

    def test_single_box_merge_never_refreshes_clean_motion_or_identity(self):
        from merge_replay import replay
        for method in ("overlap","motion","appearance"):
            for case in ("unequal","balanced","drift","arrival","interruption"):
                trial = replay(case,True,method)
                self.assertGreater(trial["merged_frames"],0)
                self.assertEqual(trial["unsafe_ms"],0)
                self.assertEqual(trial["wrong_clean_ms"],0)
                self.assertEqual(trial["recovery_ms"],400)
                self.assertTrue(all(blocked for _,name,_,blocked,_ in trial["timeline"] if not name))
        self.assertEqual(replay("unequal",False)["unsafe_ms"],1200)
        self.assertEqual(replay("starts-merged",True)["unsafe_ms"],1600)
        for case in ("departure","single-growth"):
            self.assertEqual(replay(case,True), replay(case,False))

    def test_merged_boxes_do_not_displace_clean_tracks_and_reset_on_cut(self):
        pair = [Detection((0,0,80,90)),Detection((90,0,130,75))]
        group = [Detection((0,0,130,90))]
        for epoch,tick in [("new",2),("one",4)]:
            tracker = Tracker()
            tracker.step("one",0,pair)
            old = dict(tracker.tracks)
            merged, = tracker.step("one",1,group)
            self.assertTrue(merged.obstructed)
            self.assertNotIn(merged.track,tracker.tracks)
            self.assertEqual(tracker.tracks,old)
            fresh, = tracker.step(epoch,tick,group)
            self.assertFalse(fresh.obstructed)
            self.assertFalse(tracker.merges)
