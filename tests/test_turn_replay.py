import unittest
from identity import IdentityGate,Observation
from turn_replay import scenario,platform


class TurnRecoveryTest(unittest.TestCase):
    def test_delay_and_errors(self):
        for mode in ("turn","miss"):
            self.assertEqual(scenario(mode,0)["after"]["reacquire_ms"],1000)
            case = scenario(mode,5)
            self.assertEqual(case["before"]["wrong_ms"],600)
            self.assertEqual(case["after"]["wrong_ms"],0)
            self.assertEqual(case["before"]["correct"],case["after"]["correct"])
            self.assertIsNone(scenario(mode,16)["after"]["reacquire_ms"])
        case = scenario("replacement",5)
        self.assertEqual(case["before"],case["after"])

    def test_fresh_ids_and_gaps(self):
        with self.assertRaises(ValueError):
            IdentityGate(["Nova"],recovery_needed=2)
        for action in ("new","cut","gap","expired","same"):
            gate = IdentityGate(["Nova"],recovery_needed=6)
            obs = Observation(1,{"Nova":.95})
            for t in range(3):
                shown=gate.update(0,t,[obs])
            self.assertEqual(shown,{1:"Nova"})
            gate.update(0,3,[])
            self.assertFalse(gate.tracks)
            if action=="expired":
                for t in (4,5):
                    gate.update(0,t,[])
            start = {"expired":6,"gap":5}.get(action,4)
            for i in range(3):
                event = Observation(1,obs.scores,new_track=action=="new" and i==0)
                shown = gate.update(int(action=="cut"),start+i,[event])
                if i<2:
                    self.assertEqual(shown,{})
            self.assertEqual(shown,{} if action=="same" else {1:"Nova"})

    def test_no_confidence_transfer_on_recycled_track(self):
        gate = IdentityGate(["Nova"])
        for t in range(3):
            gate.update(0,t,[Observation(2,{"Nova":.96})])
        self.assertEqual(gate.update(0,3,[Observation(2,{"Nova":.85},new_track=True)]),{})

    def test_timing_trace(self):
        box=[0,0,30,40]
        anchors=dict(source="example",boxes=[box]*12)
        trace=dict(status="measured",source="example",hz=5,frames=[
            dict(timestamp=(i+.5)/5,items=[] if i==8 else [dict(box=box,appearance=[.3])])
            for i in range(12)])
        clean,wrong = platform(trace,anchors)
        self.assertIsNone(clean["after"]["reacquire_ms"])
        self.assertEqual(wrong["before"]["wrong_ms"],200)
        self.assertEqual(wrong["after"]["wrong_ms"],0)
        with self.assertRaises(ValueError):
            platform(trace,anchors|dict(source="another"))
