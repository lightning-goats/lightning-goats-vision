from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from reader_recovery import attempts, StopTrial
import vision_control


class ReaderRecovery(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(vision_control, "CONTROL", root / "state"))
        self.failure = {"status":"Video ended", "camera_failure":"Video ended", "reader_stopped":True}

    def test_bounded_backoff_then_restart(self):
        calls = []
        waits = []
        def run(index):
            calls.append((index,sum(waits)))
            return self.failure if index < 2 else {"status":"measured"}
        self.assertEqual(attempts(run, 2, sleep=waits.append)["status"], "measured")
        self.assertEqual(calls, [(0,0),(1,5),(2,20)])
        run = Mock(return_value=self.failure)
        self.assertEqual(attempts(run, 2, sleep=waits.append), self.failure)
        self.assertEqual(run.call_count, 3)

    def test_no_retry_other_faults_or_unfinished_shutdown(self):
        for failure in [self.failure | {"reader_stopped":False}, {"status":"TimeoutError"},
                        self.failure | {"status":"OBS counters or scene changed"},
                        self.failure | {"status":"PermissionError", "camera_failure":"PermissionError"}]:
            run = Mock(return_value=failure)
            self.assertEqual(attempts(run, 2, sleep=self.fail), failure)
            run.assert_called_once_with(0)

    def test_disable_and_resume_invalidates_reconnect(self):
        def stop(_):
            vision_control.set_mode("disabled")
            vision_control.set_mode("collection")
        run = Mock(return_value=self.failure)
        with self.assertRaises(StopTrial):
            attempts(run, 2, sleep=stop)
        run.assert_called_once_with(0)

    def test_trial_starts_fresh_reader_after_loss(self):
        from contextlib import nullcontext
        import reader_trial as reader

        feeds = []
        phases = []

        def fake_phase(ws, rows, phase, seconds, feed=None, consumer=None):
            phases.append(phase)
            if phase == "warmup":
                self.assertFalse(feed.latest)
                feeds.append(feed)
                feed.accept("synthetic", 1, 0)
                feed.hardware = True
            if phase == "reader":
                if len(feeds) == 1:
                    raise reader.CameraLoss("Video ended")
                rows.extend([{"phase": phase, "decoded": n} for n in (1, 901)])
            return {"duration_s": seconds}

        def run(index):
            report = {"samples":[]}
            try:
                reader.trial(30, report)
                report["status"] = "measured"
            except StopTrial as reason:
                report["status"] = str(reason)
            return report

        with patch.object(reader, "available"), patch.object(reader, "defer_reason", return_value=None), \
                patch.object(reader, "connection", side_effect=lambda: nullcontext()), \
                patch.object(reader.Feed, "run", lambda self: self.stop.wait(2)), \
                patch.object(reader, "phase", fake_phase), patch.object(reader, "compare", return_value={}):
            report = attempts(run, 1, sleep=lambda _:None)
        self.assertEqual(report["status"], "measured")
        self.assertEqual(phases, ["baseline","warmup","reader","baseline","warmup","reader","recovery"])
        self.assertIsNot(feeds[0], feeds[1])
        self.assertTrue(all(f.stop.is_set() and not f.latest for f in feeds))


class TrainingDayTest(unittest.TestCase):
    def test_training_days_only_in_denver(self):
        from datetime import datetime, UTC
        from reader_trial import training_day
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"recording-days.json").write_text('{"2026-12-18":"train","2026-12-19":"holdout"}')
            self.assertEqual(training_day(datetime(2026,12,19,6,59,tzinfo=UTC),root),"2026-12-18")
            for day in (19,20):
                with self.assertRaises(StopTrial):
                    training_day(datetime(2026,12,day,7,tzinfo=UTC),root)
