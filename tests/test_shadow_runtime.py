from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from dashboard import Store, dispatch
from reader_trial import Feed, StopTrial
from shadow_detection import Consumer
import shadow_runtime as runtime
import vision_control


def sample(temp=74):
    return {"cpu": {"cpu_c": 90, "critical_c": 100},
            "gpu": {"gpu_c": temp, "free_mib": 3300, "busy_pct": 20, "encoder_pct": 10}}


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(vision_control, "CONTROL", self.root / "control.json"))
        self.status = self.root / "shadow-status.json"
        self.enterContext(patch.object(runtime, "STATUS", self.status))

    def test_escalation_and_uninterrupted_recovery(self):
        gov = runtime.Governor()
        for now, stage in ((0,1), (2,2), (4,3)):
            policy = gov.observe(now, sample(78))
            self.assertEqual((policy.stage, policy.reason), (stage, "GPU heat"))
        for now in range(6, 22, 2):
            self.assertTrue(gov.observe(now, sample()).suspended)
        self.assertTrue(gov.observe(22, sample(79)).suspended)
        for now in range(24, 86, 2):
            self.assertEqual(gov.observe(now, sample()).stage, 3-(now-24)//20)
        with self.assertRaises(ValueError):
            gov.observe(90, sample())

    def test_suspend_inflight_and_drop_motion_history(self):
        feed = Feed()
        consumer = Consumer(feed, None, 5, track=True)
        model = Mock()
        boxes = [Mock(score=.6, box=(1,2,30,50))]
        model.detect.return_value = boxes
        def run(stamp):
            consumer.checked = stamp
            feed.accept(Mock(), stamp, stamp-10)
            with patch("shadow_detection.time.monotonic", return_value=stamp):
                consumer.process(model)
        run(10)
        def pause(*args, **kwargs):
            consumer.policy = runtime.Policy(3, "GPU heat", 1)
            return boxes
        model.detect.side_effect = pause
        run(10.1)
        self.assertIsNone(consumer.last_result)
        run(10.2)
        self.assertFalse(consumer.tracker.tracks)
        self.assertEqual(model.detect.call_count, 2)
        model.detect.side_effect = None
        consumer.policy = runtime.Policy(2, "recovering", 1)
        run(10.25)
        self.assertEqual([r["tracks"][0]["id"] for r in consumer.records], [1,2])

    def test_disconnect_or_disable_during_inference(self):
        for reason in ("disconnect", "disable"):
            feed = Feed()
            consumer = Consumer(feed, None, 1)
            consumer.checked = 10.
            feed.accept(Mock(), 10, 0)
            def fail(*args, **kwargs):
                if reason == "disconnect":
                    feed.error = "Video ended"
                else:
                    vision_control.set_mode("disabled")
                    vision_control.set_mode("collection")
                return [Mock(score=.8)]
            with patch("shadow_detection.time.monotonic", return_value=10), self.assertRaises(StopTrial):
                consumer.process(Mock(detect=fail))
            self.assertFalse(consumer.records)

    @unittest.skipUnless(find_spec("PIL"), "Uses capture writer")
    def test_bounded_public_status_and_stop(self):
        store = Store(self.root/"db")
        item = {"expired":False,"proposals":2, "tracks":[{"id":12}]}
        consumer = Mock(records=[item], hz=1, last_result=(10., item, 0))
        with patch("shadow_runtime.time.time", return_value=50), patch("shadow_runtime.time.monotonic", return_value=10.1):
            runtime.publish(runtime.Policy(2, "GPU load"), consumer)
            self.assertTrue(runtime.pause_optional())
            result = json.loads(dispatch(store,"GET","/api/shadow")[2])
            self.assertEqual(result["proposals"], 2)
            self.assertNotIn("tracks", result)
            self.assertNotIn("proposals", runtime.read(now=50.6))
            self.assertEqual(runtime.read(now=56), {"mode":"stale"})
            vision_control.set_mode("disabled")
            self.assertEqual(json.loads(dispatch(store,"GET","/api/shadow")[2]), {"mode":"disabled"})
            runtime.publish()
            self.assertFalse(runtime.pause_optional())
        for phase in runtime.PHASES:
            runtime.publish(phase=phase)
            self.assertEqual(runtime.read(), {"mode":phase})
        self.status.write_text('{"mode":"invalid"}')
        self.assertTrue(runtime.pause_optional())

    def test_invalid_monitor_and_frame_clocks(self):
        feed = Feed()
        feed.accept(Mock(), 20., 1.)
        for now, pts in ((20.1, float("nan")), (float("inf"), 1.1), (19., 1.1)):
            with self.assertRaises(StopTrial):
                feed.accept(Mock(), now, pts)
        self.assertEqual(feed.count, 1)
        worker = Consumer(feed, None, 1)
        worker.checked = 19.
        model = Mock()
        with patch("shadow_detection.time.monotonic", return_value=19.9):
            worker.process(model)
        model.detect.assert_not_called()
        worker.checked = float("nan")
        with self.assertRaises(StopTrial):
            worker.check(20.)
        governor = runtime.Governor()
        with self.assertRaises(ValueError):
            governor.observe(20., sample(float("nan")))
        self.assertIsNone(governor.last)

    def test_bounded_frame_age(self):
        data = dict(mode="sampling", updated=10, reason="stable", target_hz=1,
                    samples=5, proposals=2, frame_age_ms=150)
        self.status.write_text(json.dumps(data))
        self.assertEqual(runtime.read(now=10.25)["proposals"], 2)
        self.assertNotIn("proposals", runtime.read(now=10.5))
        for invalid in (-100, True, 0.1, float("nan")):
            self.status.write_text(json.dumps(dict(data, frame_age_ms=invalid)))
            self.assertEqual(runtime.read(now=10.25), {"mode":"unavailable"})
        self.status.write_text(json.dumps(data).ljust(1025))
        self.assertEqual(runtime.read(now=10), {"mode":"unavailable"})
