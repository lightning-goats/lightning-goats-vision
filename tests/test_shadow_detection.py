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
        self.model.detect.return_value = [1, 2]
        self.feed.accept(Mock(), 10, 0)

    @patch("shadow_detection.collection_allowed", return_value=True)
    def test_no_duplicate_stale_or_expired_proposals(self, _):
        with patch("shadow_detection.time.monotonic", side_effect=[10, 10.01, 10.2, 10.21, 10.22]):
            self.worker.process(self.model)
            self.worker.process(self.model)
        self.model.detect.assert_called_once()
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
