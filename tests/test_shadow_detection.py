import unittest
from unittest.mock import Mock, patch

from profile_trial import StopTrial
from reader_trial import Feed
from shadow_detection import Consumer


class ShadowTest(unittest.TestCase):
    def setUp(self):
        self.feed = Feed()
        self.worker = Consumer(self.feed, None, 1)
        self.worker.checked = 10
        self.model = Mock()
        self.model.detect.return_value = [Mock(score=.3), Mock(score=.4)]
        self.feed.accept(Mock(), 10, 0)

    @patch("shadow_detection.collection_allowed", return_value=True)
    def test_no_duplicate_stale_or_expired_proposals(self, _):
        with patch("shadow_detection.time.monotonic", side_effect=[10, 10.01, 10.2, 10.21, 10.22]):
            self.worker.process(self.model)
            self.worker.process(self.model)
        self.model.detect.assert_called_once()
        self.assertEqual(self.worker.records[0]["proposals"], 1)
        self.assertEqual(self.worker.records[0]["at_20"], 2)
        self.assertEqual(self.worker.summary()["frames_with_proposals"], 1)
        self.feed.accept(Mock(), 10.3, .3)
        with patch("shadow_detection.time.monotonic", side_effect=[10.6, 10.6]):
            self.worker.process(self.model)
        self.assertEqual(self.worker.skipped, 2)
        self.feed.accept(Mock(), 10.7, .7)
        with patch("shadow_detection.time.monotonic", side_effect=[10.7, 10.7, 11.5]):
            self.worker.process(self.model)
        self.assertEqual(self.worker.records[-1]["proposals"], 0)
        self.assertEqual(self.worker.interval, 2)

    def test_disable_and_stale_health(self):
        with patch("shadow_detection.collection_allowed", return_value=False), self.assertRaises(StopTrial):
            self.worker.process(self.model)
        with patch("shadow_detection.collection_allowed", return_value=True), \
                patch("shadow_detection.time.monotonic", return_value=14), self.assertRaises(StopTrial):
            self.worker.process(self.model)
        self.model.detect.assert_not_called()

    @patch("shadow_detection.collection_allowed", return_value=True)
    def test_private_motion_continuity_and_late_reset(self, _):
        worker = Consumer(self.feed, None, 5, track=True)
        worker.checked = 10.
        self.model.detect.return_value = [Mock(score=.5, box=(1, 2, 14, 18))]
        for stamp in (10, 10.2, 10.6):
            if stamp > 10:
                self.feed.accept(Mock(), stamp, stamp-10)
            with patch("shadow_detection.time.monotonic", return_value=stamp):
                worker.process(self.model)
        self.assertEqual([r["tracks"][0]["id"] for r in worker.records], [1, 1, 2])
        self.assertEqual(set(worker.records[-1]["tracks"][0]), {"id", "blocked"})

    @patch("shadow_detection.collection_allowed", return_value=True)
    def test_suppressed_alternative_blocks_tracking_without_extra_calls(self, _):
        from regions import suppress
        from merge_replay import Box
        a,b = Box((0,0,60,80),.9),Box((8,0,68,80),.8)
        worker = Consumer(self.feed,None,5,track=True)
        worker.checked = 10.
        def detect(image, *, threshold, warnings):
            self.assertEqual(threshold,.20)
            self.assertEqual(warnings,set())
            return suppress([a,b] if self.model.detect.call_count==1 else [a],warnings=warnings)
        self.model.detect.side_effect = detect
        for stamp in (10,10.2,10.4,10.6):
            if stamp>10:
                self.feed.accept(Mock(),stamp,stamp-10)
            with patch("shadow_detection.time.monotonic",return_value=stamp):
                worker.process(self.model)
        self.assertEqual(self.model.detect.call_count,4)
        self.assertTrue(all(r["proposals"]==1 and r["tracks"][0]["blocked"] for r in worker.records))

    @patch("shadow_detection.collection_allowed", return_value=True)
    def test_geometry_is_opt_in_bounded_and_discarded_when_late(self, _):
        from types import SimpleNamespace
        boxes = [SimpleNamespace(score=.8, box=(i*30,1,i*30+20,61)) for i in range(10)]
        self.model.detect.return_value = boxes
        for enabled in (False,True):
            worker = Consumer(self.feed,None,1,track=True,geometry=enabled)
            worker.checked = 10
            with patch("shadow_detection.time.monotonic",return_value=10):
                worker.process(self.model)
            row = worker.records[0]
            self.assertEqual("geometry" in row,enabled)
            if enabled:
                self.assertTrue(row["geometry"]["truncated"])
                self.assertEqual(len(row["geometry"]["proposals"]),8)
                self.feed.accept(Mock(),10.4,.4)
                with patch("shadow_detection.time.monotonic",side_effect=[10.4,10.4,11.2]):
                    worker.process(self.model)
                self.assertEqual(worker.records[-1]["geometry"]["proposals"],[])
