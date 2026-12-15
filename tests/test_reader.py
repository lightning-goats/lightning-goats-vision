import unittest
from unittest.mock import patch
from reader_trial import Feed, StopTrial, guard


class ReaderTest(unittest.TestCase):
    def test_only_initial_unstamped_frames_can_be_discarded(self):
        from types import SimpleNamespace
        feed = Feed()
        missing = SimpleNamespace(pts=None, time_base=None)
        self.assertFalse(feed.timestamped(missing))
        self.assertTrue(feed.timestamped(SimpleNamespace(pts=0, time_base=.02)))
        feed.accept("first", 1, 0)
        with self.assertRaises(StopTrial):
            feed.timestamped(missing)
        feed = Feed()
        for i in range(5):
            self.assertFalse(feed.timestamped(missing))
        with self.assertRaises(StopTrial):
            feed.timestamped(missing)

    def test_latest_only_and_burst_then_drift(self):
        feed = Feed()
        for i in range(30):
            feed.accept(i, i/100, i/30)
        self.assertEqual(list(feed.latest), [(.29, 30, 29)])
        with self.assertRaisesRegex(StopTrial, "behind"):
            feed.accept(30, 1.1, 1)

    def test_timestamps_must_advance(self):
        for pts in (1, .5, 2):
            feed = Feed()
            feed.accept("first", 0, 1)
            with self.assertRaisesRegex(StopTrial, "Timestamp"):
                feed.accept("next", .05, pts)

    @patch("pascal_probe.collection_allowed", return_value=True)
    def test_guard_checks_broadcast_and_pressure(self, _):
        reading = dict(active=True, reconnecting=False, fps=30, settings_id="test", duration_ms=100,
                       rendering_missed=0, encoding_skipped=0, network_dropped=0,
                       cpu=dict(cpu_c=98, critical_c=100, throttle_total=4),
                       gpu=dict(sm="6.1", name="GTX 1050 Ti", free_mib=3500,
                                busy_pct=15, encoder_pct=12, gpu_c=75))
        hot = reading | {"cpu": reading["cpu"] | {"cpu_c": 100}}
        guard([reading], hot)
        with self.assertRaisesRegex(StopTrial, "temperature"):
            guard([reading, hot], hot)
        with self.assertRaisesRegex(StopTrial, "counters"):
            guard([reading], reading | {"rendering_missed": 1})
        with self.assertRaisesRegex(RuntimeError, "headroom"):
            guard([reading], reading | {"gpu": reading["gpu"] | {"gpu_c": 83}})
