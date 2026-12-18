from datetime import datetime, UTC, timedelta
import unittest
from unittest.mock import patch

import fit_guard as guard


class FitTest(unittest.TestCase):
    def setUp(self):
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
