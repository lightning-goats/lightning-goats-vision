from unittest import TestCase

from display_audit import fixture
from motion_gaps import COUNTS,measure,summarize


def sample():
    return dict(dict.fromkeys(COUNTS,0),ages=[100,150],distances=[4,9],drawn=2,visible=3)


class GapTest(TestCase):
    def test_nearest_rank_and_safety(self):
        r=sample()
        result=summarize({"cross":r},"guard")
        self.assertEqual(result["distance"],[4,9])
        self.assertEqual(result["age"],[100,150])
        for change in (dict(duplicate=1),dict(expired=1),dict(ages=[100,300]),dict(absent=1)):
            with self.assertRaises(ValueError):
                summarize({"cross":r|change},"guard")
        with self.assertRaises(ValueError):
            list(measure(fixture()["encounters"],lambda args:{}))

    def test_double_motion_keeps_five_hz_and_runs_tracking(self):
        normal=fixture()["encounters"]
        faster=fixture(stride=2)["encounters"]
        for standard,fast in zip(normal,faster,strict=True):
            self.assertEqual(standard["encounter"],fast["encounter"])
            self.assertEqual(len(fast["frames"]),10)
            self.assertEqual(fast["frames"][1]["ms"],200)
            self.assertEqual(fast["frames"][1]["animals"][0]["box"],
                             standard["frames"][2]["animals"][0]["box"])
            self.assertEqual(fast["frames"][1]["tags"],[])
        def trial(args):
            return {clip["encounter"]:sample() for clip in args[0]}
        fast_rows=list(measure(faster,trial,fast=True))
        self.assertEqual({r["shift"] for r in fast_rows},{-1,0,1})
        self.assertEqual(len(fast_rows),50)
        self.assertEqual(len(list(measure(normal,trial))),40)

    def test_motion_regression(self):
        def unsafe(params):
            return {clip["encounter"]:sample()|dict(wrong=1) for clip in params[0]}
        with self.assertRaisesRegex(ValueError,"misplaced"):
            list(measure(fixture()["encounters"],unsafe))

    def test_mixed_motion_and_cut(self):
        clips=fixture(spectator=True)["encounters"]
        cut=next(c for c in clips if c["encounter"]=="camera-cut")
        initial=cut["frames"][9]
        self.assertTrue(any(t["name"]=="Newton" for t in initial["tags"]))
        self.assertFalse(cut["frames"][10]["tags"])
        self.assertEqual(initial["epoch"]+1,cut["frames"][10]["epoch"])
        def trial(args):
            return {c["encounter"]:sample()|dict(unsupported=int(args[5]!="strict")) for c in clips}
        rows=list(measure(clips,trial,compare=True))
        self.assertEqual(len(rows),24)
        self.assertTrue(all(r["unsupported"]==0 for r in rows if r["limit"]=="strict"))
        with self.assertRaises(ValueError):
            list(measure(clips,lambda args:{c["encounter"]:sample()|dict(unsupported=1) for c in clips},
                         compare=True))
