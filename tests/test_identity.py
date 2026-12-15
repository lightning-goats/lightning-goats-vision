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

    def test_annotated_replay_reports_failure(self):
        scenarios = report()["scenarios"]
        self.assertTrue(all(run["duplicate_name_frames"] == 0 for run in scenarios.values()))
        self.assertEqual(scenarios["similar-goats-cross"]["wrong_name_ms"], 0)
        self.assertEqual(scenarios["confident-wrong-identity"]["wrong_name_ms"], 600)
        self.assertEqual(len(scenarios["confident-wrong-identity"]["wrong_frames"]), 3)
