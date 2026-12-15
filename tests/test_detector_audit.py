import json
import sqlite3
import unittest

from detector_audit import audit, match
from detector_sweep import check_sample, compare
from recognition import digest


class AuditTest(unittest.TestCase):
    def test_sweep_uses_one_detection_set_and_excludes_reserved_sessions(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE dataset_roles(kind, identifier, split)")
        for split in ("train", "validation", "holdout"):
            db.execute("INSERT INTO dataset_roles VALUES ('session',?,?)", (split, split))
        check_sample(db, "train", {"source": "train"})
        for source in ("missing", "validation", "holdout"):
            with self.assertRaisesRegex(ValueError, "training images"):
                check_sample(db, source, {"source": source})
        with self.assertRaisesRegex(ValueError, "same JPEG"):
            check_sample(db, "train", {"source": "holdout"})
        targets = [[0, 0, 10, 10], [30, 0, 40, 10]]
        rows = compare(targets, [{"box": targets[0], "score": .4},
                                 {"box": targets[1], "score": .1},
                                 {"box": [0, 15, 8, 20], "score": .15}])
        self.assertEqual([r["hits"] for r in rows], [2, 2, 1, 1, 1, 0])
        self.assertEqual([r["unmatched"] for r in rows], [1, 1, 0, 0, 0, 0])
        self.assertEqual(rows[4]["missed"], [1])

    def test_each_proposal_can_credit_only_one_target(self):
        targets = [(0, 0, 10, 10), (2, 0, 12, 10)]
        boxes = [{"box": (1, 0, 11, 10)}, {"box": (-3, 0, 7, 10)}]
        self.assertEqual(len(match(targets, boxes[:1])), 1)
        self.assertEqual(match(targets, boxes), {1: 0, 0: 1})
        self.assertEqual(match(targets, []), {})

    def test_exclude_later_and_automatic_annotations_and_reserved_days(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE crops(id, provenance, label, revision);
            CREATE TABLE snapshot_runs(checksum, report);
        """)
        report = {"processed": "2025-05-01T12:00:00Z", "threshold": .4, "backend": "cuda",
                  "detector": "test", "detections": [{"box": [0, 0, 10, 10]}]}
        db.execute("INSERT INTO snapshot_runs VALUES (?,?)", ("1", json.dumps(report)))
        samples = []
        for i, (role, day) in enumerate([("train", 1)]*4 + [("validation", 2), ("holdout", 3)]):
            crop = digest(i)
            samples.append({"id": crop, "revision": 1, "session": str(day), "label": "Nova",
                            "day": f"2025-05-{day:02d}", "related_group": crop, "split": role,
                            "reviewed_utc": "2025-05-01T13:00:00Z" if i == 1 else "2025-05-01T10:00:00Z"})
            if role != "train":
                db.execute("INSERT INTO snapshot_runs VALUES (?,?)", (str(day), "unused"))
                continue
            meta = {"origin": "instar-snapshot" if i == 2 else "instar-manual", "session": "1",
                    "box": [12, 12, 25, 25] if i == 3 else [0, 0, 10, 10]}
            db.execute("INSERT INTO crops VALUES (?,?,?,?)", (crop, json.dumps(meta), "Nova", 1))
        manifest = {"schema": 1, "embedding_revision": "test", "synthetic": False, "samples": samples}
        manifest["dataset_version"] = digest(manifest)
        result, = audit(db, manifest)["runs"]
        self.assertEqual((result["targets"], result["hits"]), (2, 1))
        self.assertEqual(result["frames"][0]["missed_crops"], [digest(3)])
        report["comparison"] = {"threshold": .3, "truncated": False,
                                "extra": [{"box": [12, 12, 25, 25], "score": .32}]}
        db.execute("UPDATE snapshot_runs SET report=? WHERE checksum='1'", (json.dumps(report),))
        runs = audit(db, manifest)["runs"]
        self.assertEqual([(r["threshold"], r["hits"]) for r in runs], [(.3, 2), (.4, 1)])
        report["comparison"]["truncated"] = True
        db.execute("UPDATE snapshot_runs SET report=? WHERE checksum='1'", (json.dumps(report),))
        self.assertEqual(audit(db, manifest)["runs"], [result])
        db.execute("UPDATE crops SET revision=2")
        with self.assertRaisesRegex(ValueError, "changed"):
            audit(db, manifest)
        samples[0]["label"] = "Newton"
        with self.assertRaisesRegex(ValueError, "unchanged"):
            audit(db, manifest)
