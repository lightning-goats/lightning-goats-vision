import unittest

from compare_broadcast import compare
from host_pressure import stream_events


class BroadcastComparisonTest(unittest.TestCase):
    def test_stream_status_only_reports_markers(self):
        lines = ["08:00:00.000: ==== Streaming Start ====",
                 "08:30:00.125: Output Reconnecting in 1.00 seconds",
                 "08:30:01.333: Connection to example successful"]
        self.assertEqual(stream_events([]), {"output": "unknown", "reconnects": 0})
        self.assertEqual(stream_events(lines), {"output": "reconnected", "event_time": "08:30:01", "reconnects": 1})
        self.assertEqual(stream_events(lines + ["08:34:11.208: ==== Streaming Stop ===="])["output"], "stop logged")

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
