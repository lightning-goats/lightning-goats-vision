import unittest

from scale_controls import frames, measure
from scale_replay import ScaleVeto


class ScaleControls(unittest.TestCase):
    def test_turn_and_composite_share_observations(self):
        for hz in (1,5):
            for a,b in (("turn","wide-merge"), ("approach","gradual-merge")):
                self.assertEqual([box for box,_ in frames(a,hz)], [box for box,_ in frames(b,hz)])
                self.assertNotEqual(list(frames(a,hz)),list(frames(b,hz)))
                for policy in ("original","area","aspect","perspective"):
                    def decisions(case):
                        return [(t,track,held,shown) for t,track,_,held,shown in measure(case,hz,policy)["rows"]]
                    self.assertEqual(decisions(a), decisions(b))

    def test_false_holds_and_cost_of_exemptions(self):
        self.assertEqual(measure("approach",5,"area")["correct"],31)
        self.assertEqual(measure("approach",5,"perspective")["correct"],63)
        self.assertEqual(measure("gradual-merge",5,"perspective")["unsafe_ms"],5800)
        for hz in (1,5):
            self.assertEqual(measure("wide-merge",hz,"area")["visible_after_10s_ms"],2000//hz)
            self.assertEqual(measure("uniform-merge",hz,"aspect")["unsafe_ms"],6000)
            self.assertEqual(measure("uniform-merge",hz,"perspective")["unsafe_ms"],0)
            self.assertEqual(measure("unchanged-merge",hz,"area")["unsafe_ms"],6000)

    def test_perspective_requires_uninterrupted_unblocked_evidence(self):
        for middle in ("clear","blocked","missing"):
            gate = ScaleVeto(perspective=True)
            def visit(t,size):
                return gate.step(t,[] if t==2 and middle=="missing" else [
                    dict(track=1,box=(0,0,size,size),blocked=t==2 and middle=="blocked")])
            self.assertFalse(visit(1,60))
            self.assertFalse(visit(2,75))
            self.assertEqual(visit(3,100), set() if middle=="clear" else {1})

    def test_hold_survives_later_smooth_growth(self):
        gate = ScaleVeto(perspective=True)
        for t,size in enumerate((30,60,75,100)):
            self.assertEqual(gate.step(t,[dict(track=1,box=(0,0,size,size),blocked=False)]),
                             {1} if t else set())
        for factor in (0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ScaleVeto(factor)
