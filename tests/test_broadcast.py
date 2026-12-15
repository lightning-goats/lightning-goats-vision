import unittest

from compare_broadcast import compare


class BroadcastComparisonTest(unittest.TestCase):
    def test_comparison_preserves_unavailable_data_and_accepts_threshold_boundary(self):
        baseline = {"settings_id": "scene", "duration_s": 60,
                    "start": {"rendering_missed": 1, "rendering_total": 1000},
                    "end": {"rendering_missed": 2, "rendering_total": 2000}}
        candidate = {**baseline, "end": {"rendering_missed": 3, "rendering_total": 2000}}
        metrics = compare(baseline, candidate)["metrics"]
        self.assertEqual(metrics["rendering_lag"]["change_percentage_points"], 0.1)
        self.assertTrue(metrics["rendering_lag"]["within_initial_lag_target"])
        self.assertEqual(metrics["encoding_lag"]["baseline"]["status"], "unavailable")
        candidate["end"]["rendering_missed"] = 0
        self.assertEqual(compare(baseline, candidate)["metrics"]["rendering_lag"]["candidate"]["status"],
                         "invalid counters or reset")
        candidate["end"]["rendering_missed"] = 4
        self.assertFalse(compare(baseline, candidate)["metrics"]["rendering_lag"]["within_initial_lag_target"])

    def test_requires_matching_settings(self):
        with self.assertRaises(ValueError):
            compare({"settings_id": "one"}, {"settings_id": "two"})
