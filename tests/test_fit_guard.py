from datetime import datetime, UTC, timedelta
import unittest
from unittest.mock import patch

import fit_guard as guard


class FitTest(unittest.TestCase):
    def setUp(self):
        self.gap = self.enterContext(patch("fit_guard.timer_gap", return_value=True))
        self.limits = self.enterContext(patch("fit_guard.constrained", return_value=True))
        self.gate = self.enterContext(patch("fit_guard.OverlayGate")).return_value
        self.workers = self.enterContext(patch("fit_guard.subprocess.check_output",
                                              return_value="inactive\n\ninactive\n"))
        self.stats = self.enterContext(patch("fit_guard.public_stats", return_value={
            "updated": datetime.now(UTC).isoformat(), "state":"streaming", "duration_s":61,
            "fps":30, "render_ms":4, "metrics":{"encoding_lag":{"count":0}}}))
        self.cool = {"cpu_c":87, "critical_c":100, "throttle_total":20}
        self.cpu = self.enterContext(patch("fit_guard.cpu_state", return_value=self.cool))
        self.sleep = self.enterContext(patch("fit_guard.time.sleep"))

    def test_stop_on_stale_or_degraded_broadcast(self):
        fit = guard.FitGuard()
        self.assertIsNone(fit.reason())
        for change in ({"state":"offline"}, {"duration_s":15}, {"fps":23}, {"render_ms":21},
                       {"metrics":{"encoding_lag":{"count":1}}},
                       {"updated":(datetime.now(UTC)-timedelta(seconds=9)).isoformat()}):
            with patch.dict(self.stats.return_value, change):
                self.assertIn("OBS", fit.reason())

    def test_limits_workers_and_disable(self):
        fit = guard.FitGuard()
        self.limits.return_value = False
        self.assertIn("limits", fit.reason())
        self.limits.return_value = True
        self.gap.return_value = False
        self.assertIn("timer gap", fit.reason())
        self.gap.return_value = True
        self.workers.return_value = "inactive\nactive"
        self.assertIn("camera", fit.reason())
        self.gate.allows_output.return_value = False
        self.assertIn("control", fit.reason())

    def test_yield_and_stop(self):
        fit = guard.FitGuard()
        self.assertIsNone(fit.reason())
        self.cool["throttle_total"] += 1
        self.assertIsNone(fit.reason())
        self.sleep.assert_called_once_with(.5)
        self.cool["cpu_c"] = 98
        self.assertIn("Persistent", fit.reason())
        self.cool["cpu_c"] = 100
        self.cpu.side_effect = [self.cool, dict(self.cool, cpu_c=88)]
        self.assertIsNone(fit.reason())
        self.sleep.assert_called_with(.5)
        self.cpu.side_effect = [None]
        self.assertIn("unavailable", fit.reason())

    def test_reader_fit_exclusion_and_exception_release(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder:
            base = Path(folder)
            with patch.object(guard, "__file__", str(base / "fit_guard.py")):
                with self.assertRaisesRegex(SystemExit, "lock unavailable"):
                    with guard.diagnostic(True):
                        self.fail()
                local = base / "local"
                local.mkdir()
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    with guard.diagnostic(True) as check:
                        check()
                        with guard.reserve_reader(local) as second:
                            self.assertFalse(second)
                        raise RuntimeError("interrupted")
                with guard.reserve_reader(local) as reader:
                    self.assertTrue(reader)
                    with self.assertRaisesRegex(SystemExit, "lock unavailable"):
                        with guard.diagnostic(True):
                            self.fail()
                with patch.object(guard, "obs_running", return_value=True):
                    with self.assertRaisesRegex(SystemExit, "OBS open"):
                        with guard.diagnostic(False):
                            self.fail()


class TimerTest(unittest.TestCase):
    @patch("fit_guard.time.time_ns", return_value=1_000_000_000)
    @patch("fit_guard.subprocess.check_output")
    def test_full_runtime_gap_and_missing_telemetry(self, command, _):
        import json
        a = {"unit":"lightning-goats-review-import.timer", "next":91_000_001}
        b = {"unit":"lightning-goats-snapshots.timer", "next":120_000_000}
        command.return_value = json.dumps([a,b])
        self.assertTrue(guard.timer_gap())
        self.assertFalse(guard.timer_gap(lead_seconds=85))
        self.assertFalse(guard.timer_gap(lead_seconds=-1))
        command.return_value = json.dumps([dict(a,next=176_000_001),dict(b,next=176_000_000)])
        self.assertFalse(guard.timer_gap(lead_seconds=85))
        command.return_value = json.dumps([dict(a,next=176_000_001),dict(b,next=176_000_001)])
        self.assertTrue(guard.timer_gap(lead_seconds=85))
        for rows in ([a], [a,a], [a,{}], [a,dict(b,next=91_000_000)],
                     [a,dict(b,next=None)], [a,dict(b,next="unknown")]):
            command.return_value = json.dumps(rows)
            self.assertFalse(guard.timer_gap())
        command.side_effect = OSError
        self.assertFalse(guard.timer_gap())
