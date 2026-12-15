import unittest

from identity import IdentityGate, Observation
from identity_replay import report


class IdentityTest(unittest.TestCase):
    def test_hysteresis_fresh_evidence_and_reconnect(self):
        gate = IdentityGate(["Nova", "Cosmo"])
        strong = Observation(1, {"Nova": 0.95, "Cosmo": 0.05})
        weak = Observation(1, {"Nova": 0.82, "Cosmo": 0.18})
        ambiguous = Observation(1, {"Nova": 0.90, "Cosmo": 0.85})
        self.assertEqual(gate.update("one", 0, [strong]), {})
        self.assertEqual(gate.update("one", 1, [weak]), {})
        for tick in (2, 3):
            self.assertEqual(gate.update("one", tick, [strong]), {})
        self.assertEqual(gate.update("one", 4, [strong]), {1: "Nova"})
        self.assertEqual(gate.update("one", 5, [weak]), {1: "Nova"})
        self.assertEqual(gate.update("one", 6, [ambiguous]), {})
        self.assertEqual(gate.update("one", 7, [strong]), {})
        self.assertEqual(gate.update("one", 8, [strong]), {})
        self.assertEqual(gate.update("one", 9, [strong]), {1: "Nova"})
        self.assertEqual(gate.update("two", 0, [strong]), {})
        self.assertEqual(gate.update("two", 2, [strong]), {})
        self.assertEqual(gate.update("two", 2, [strong]), {})

    def test_competing_claims_and_track_loss(self):
        gate = IdentityGate(["Nova"])
        first, second = [Observation(track, {"Nova": 0.96}) for track in (1, 2)]
        for tick in range(3):
            shown = gate.update("one", tick, [first])
        self.assertEqual(shown, {1: "Nova"})
        self.assertEqual(gate.update("one", 3, [first, second]), {})
        self.assertEqual(gate.update("one", 4, []), {})
        self.assertEqual(gate.update("one", 5, [first]), {})

    def test_credible_conflict_never_acquires_and_clears_existing_name(self):
        gate = IdentityGate(["Nova","Cosmo"])
        strong = Observation(1,{"Nova":.99})
        weak = Observation(2,{"Nova":.80})
        for tick in range(3):
            shown = gate.update(0,tick,[strong])
        self.assertEqual(shown,{1:"Nova"})
        for tick in range(3,10):
            self.assertEqual(gate.update(0,tick,iter([weak,strong])),{})
        for tick in (10,11):
            self.assertEqual(gate.update(0,tick,[strong]),{})
        self.assertEqual(gate.update(0,12,[strong]),{1:"Nova"})
        for tick in range(13,20):
            self.assertEqual(gate.update(0,tick,[weak]),{})

    def test_new_name_requires_extra_confirmation_on_unbroken_track_only(self):
        gate = IdentityGate(["Nova","Cosmo"])
        first = Observation(1,{"Nova":.99})
        other = Observation(1,{"Cosmo":.99})
        for tick in range(3):
            gate.update(0,tick,[first])
        for tick in range(3,8):
            self.assertEqual(gate.update(0,tick,[other]),{})
        self.assertEqual(gate.update(0,8,[other]),{1:"Cosmo"})
        self.assertEqual(gate.update(0,9,[first]),{})
        self.assertEqual(gate.update(0,10,[]),{})
        for tick in (11,12):
            self.assertEqual(gate.update(0,tick,[first]),{})
        self.assertEqual(gate.update(0,13,[first]),{1:"Nova"})
        with self.assertRaises(ValueError):
            IdentityGate(["Nova"],switch_needed=2)

    def test_annotated_replay_reports_failure(self):
        results = report()
        scenarios = results["scenarios"]
        self.assertTrue(all(run["duplicate_name_frames"] == 0 for run in scenarios.values()))
        self.assertEqual(scenarios["similar-goats-cross"]["wrong_name_ms"], 0)
        self.assertEqual(scenarios["confident-wrong-identity"]["wrong_name_ms"], 0)
        short,long,arrival,change,obstructed,claims = results["identity_cases"]
        self.assertEqual(short["before"]["wrong_ms"],600)
        self.assertEqual(short["after"]["wrong_ms"],0)
        self.assertEqual(long["after"]["wrong_ms"],1000)
        self.assertEqual(arrival["after"]["wrong_ms"],600)
        self.assertEqual(obstructed["after"]["wrong_ms"],600)
        self.assertEqual(change["before"]["correct"]-change["after"]["correct"],3)
        self.assertEqual((claims["before"]["wrong_ms"],claims["after"]["wrong_ms"]),(800,0))
        for case in results["identity_cases"]:
            self.assertEqual(case["after"]["duplicates"],0)
            self.assertEqual(case["after"]["wrong_ms"],200*sum(
                bool(new and new!=truth) for _,_,truth,_,new in case["rows"]))
