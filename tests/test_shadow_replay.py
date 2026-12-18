import unittest
from shadow_replay import compare


DAY = "2026-12-18"


def example():
    strong = dict(box=[10,10,40,50],score=.40,warned=False)
    weak = dict(box=[20,10,60,50],score=.35,warned=False)
    times = DAY+"T20:00:00+00:00"
    return dict(status="measured",training_day=DAY,started=times,finished=times,
                reader_stopped=True,detector=dict(tracking=True,samples=3),
                detections=[dict(frame=i*30,expired=False,at_20=2,proposals=1,
                    geometry=dict(tick=tick,truncated=False,proposals=[strong,weak]),
                    tracks=[dict(id=track,blocked=False)])
                    for i,tick,track in [(1,1,1),(2,2,1),(3,4,2)]])


class ReplayTests(unittest.TestCase):
    def test_gap_resets_ids_and_weak_neighbors_block(self):
        results = compare(example(),{DAY:"train"})
        self.assertEqual(results["0.4"]["motion"]["consecutive"],1)
        self.assertEqual(results["0.4"]["motion"]["tracks"],2)
        self.assertEqual(results["0.2"]["motion"]["overlaps"],3)
        self.assertEqual(results["0.2"]["overlap"]["blocked"],6)

    def test_reject_incomplete_relabelled_or_changed_runs(self):
        for split in ("holdout","validation",None):
            with self.assertRaises(ValueError):
                compare(example(),{DAY:split})
        for key,value in (("tracks",[]),("frame",29),("expired",True),("at_20",1)):
            report = example()
            report["detections"][1][key] = value
            with self.assertRaises(ValueError):
                compare(report,{DAY:"train"})
        for key,value in (("tick",1),("truncated",True)):
            report = example()
            report["detections"][1]["geometry"][key] = value
            with self.assertRaises(ValueError):
                compare(report,{DAY:"train"})

    def test_unblocked_merge_can_receive_one_match_but_no_clean_hit(self):
        from shadow_replay import score
        samples = [dict(frame=5,boxes=[[0,0,40,40],[40,0,80,40]])]
        track = dict(box=[0,0,80,40],track=1,blocked=False)
        result = score([dict(frame=5,tracks=[track])],samples)
        self.assertEqual(result["counts"]["hits"],1)
        self.assertEqual(result["counts"]["unblocked_merges"],1)
        self.assertEqual(result["counts"]["clear_single_hits"],0)
        self.assertEqual(result["details"][0]["risky"],[1])
        with self.assertRaises(ValueError):
            score([],samples)
