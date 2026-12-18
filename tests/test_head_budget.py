from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from head_budget import trial


class BudgetTest(TestCase):
    def test_invalid_size_and_guard_stop_before_work(self):
        for invalid in (0, True, 21):
            with self.assertRaises(ValueError):
                trial(lambda: None, frames=invalid)
        with self.assertRaisesRegex(RuntimeError, "paused"):
            trial(Mock(side_effect=RuntimeError("paused")))

    @skipUnless(find_spec("numpy"), "NumPy required")
    def test_three_levels_are_repeatable_and_keep_only_digests(self):
        check = Mock()
        report = trial(check, frames=1)
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["levels"],trial(lambda: None, frames=1)["levels"])
        self.assertEqual(len(report["levels"]),3)
        for level in report["levels"]:
            self.assertEqual(set(level), {"positive","negative","adapted","digest"})
            self.assertEqual((level["positive"],level["negative"]), (16,48))
        self.assertGreaterEqual(check.call_count,8)
