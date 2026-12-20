from datetime import datetime,timedelta,UTC
from unittest import TestCase
from clip_trigger import summarize


class TriggerTests(TestCase):
    def test_time_windows_and_overlapping_categories(self):
        t=datetime.now(UTC)
        boxes=[(2,0,55,65),(23,0,90,70)]
        stats=summarize([(t,t+timedelta(seconds=s),boxes) for s in (1,6,60)])
        self.assertEqual(stats["all"],dict(count=3,median_s=6,under_six=1,under_minute=2))
        self.assertEqual(stats["all"],stats["boundary"])
        self.assertEqual(stats["all"],stats["overlap"])
        self.assertIsNone(summarize([(t,t,[])])["boundary"]["median_s"])

    def test_invalid_clock(self):
        t=datetime.now(UTC)
        with self.assertRaises(ValueError):
            summarize([(t,t-timedelta(seconds=1),[])])
