import unittest

from trial_summary import summarize


class TrialSummaryTest(unittest.TestCase):
    def test_interrupted_or_decoder_only(self):
        for status in ("measured", "interrupted"):
            with self.assertRaises(ValueError):
                summarize({"status": status})

    def test_expired_rows_and_repeated_anonymous_tracks(self):
        rows = [{"expired": False, "at_20": 2, "proposals": 1,
                 "tracks": [{"id": 7, "blocked": True}]}] * 2
        report = {"status": "measured", "comparison": {"candidate_duration_s": 4},
                  "detections": rows + [dict(rows[0], expired=True)], "detector": {"tracking": True},
                  "samples": [{"phase": phase, "cpu": {"cpu_c": 90, "throttle_total": n},
                               "gpu": {"gpu_c": 72, "free_mib": 3300}}
                              for phase in ("baseline", "reader") for n in (10, 10, 14)]}
        result = summarize(report)
        self.assertEqual(result["fresh_hz"], .5)
        self.assertEqual(result["frames_at_20"], 2)
        self.assertEqual(result["additional_boxes_at_20"], 2)
        self.assertEqual(result["observations"], 2)
        self.assertEqual(result["blocked"], 2)
        self.assertEqual(result["repeated_tracks"], 1)
        self.assertEqual(result["reader"]["throttled_intervals"], 1)
