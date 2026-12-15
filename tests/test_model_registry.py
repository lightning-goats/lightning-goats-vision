import sqlite3
import unittest

from model_registry import change, rehearse, status
from recognition import digest


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)

    def choose(self, generation):
        model = {"config": {"threshold": generation}}
        return change(self.db, "select", generation,
                      dict(artifact=model, model_sha256=digest(model)))

    def test_rehearsal(self):
        self.assertEqual([s[1] for s in rehearse()["steps"]], ["Nova", "Abstain", "Nova", None])

    def test_stale_and_repeated_rollback(self):
        first = self.choose(0)
        second = self.choose(1)
        self.choose(2)
        with self.assertRaisesRegex(ValueError, "Stale"):
            change(self.db, "clear", 2)
        for i, target in enumerate((second, first), 3):
            restored = change(self.db, "rollback", i)
            self.assertEqual(restored["model_sha256"], target["model_sha256"])
        self.assertIsNone(change(self.db, "rollback", 5)["selected"])
        with self.assertRaises(ValueError):
            change(self.db, "rollback", 6)

    def test_damaged_current(self):
        self.choose(0)
        self.choose(1)
        self.db.execute("UPDATE private_models SET package='{}' WHERE generation=2")
        self.db.commit()
        self.assertIn("error", status(self.db))
        self.assertEqual(change(self.db, "rollback", 2)["selected"], 1)

    def test_damaged_prior(self):
        self.choose(0)
        self.choose(1)
        self.db.execute("UPDATE private_models SET checksum='' WHERE generation=1")
        self.db.commit()
        with self.assertRaises(ValueError):
            change(self.db, "rollback", 2)
        self.assertEqual(status(self.db)["generation"], 2)
        self.assertIsNone(change(self.db, "clear", 2)["selected"])
