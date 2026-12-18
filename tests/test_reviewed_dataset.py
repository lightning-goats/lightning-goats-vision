from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from crop_similarity import Signature
from dashboard import Store, training_summary
from model_registry import select, status
from recognition import run
from recognition_demo import png
from reviewed_dataset import backup, extract, snapshot
from training_jobs import Jobs


def fixture_features(data):
    # Distinct patterns for the synthetic solid-color PNGs used in stdlib tests.
    from hashlib import sha256
    return [len(data), 1] + [0] * 382, Signature(int.from_bytes(sha256(data).digest()[:8],"big"), b"abc", 1.5)


class ReviewedDatasetTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Path(directory.name) / "dashboard.sqlite3")
        self.days = {"2025-03-04": "train", "2025-03-05": "validation", "2025-03-06": "holdout"}
        self.timezone = "America/Denver"

    def add(self, day, track, label, source="approved-recording"):
        stamp = f"2025-03-{day:02d}T18:00:00+00:00"
        meta = {"session": str(day), "track": str(track), "source": source, "captured_utc": stamp}
        crop_id, _ = self.store.crops.add(png((day, track, 75)), meta, 100000, 0)
        self.store.crops.edit(crop_id, label, 0, stamp)
        return crop_id

    @patch("training_jobs.collection_allowed", return_value=True)
    @patch("training_jobs.obs_running", return_value=True)
    @patch("reviewed_dataset.features", side_effect=fixture_features)
    @patch("training_jobs.FitGuard")
    def test_guarded_fit(self, guard, *_):
        jobs = Jobs(self.store)
        for row in ((4,1,"Nova"), (4,2,"Cosmo"), (5,3,"Nova")):
            self.add(*row)
        key = jobs.enqueue(self.days, {"minimum_similarity":.9, "margin":.1})
        reason = guard.return_value.reason
        reason.side_effect = ["limits", None, None, "OBS lag"]
        from fit_guard import reserve_reader
        with reserve_reader(jobs.root.parent) as held:
            self.assertTrue(held)
            self.assertEqual(jobs.execute(key, "fixture", guarded=True), "deferred")
            self.assertIn("lock unavailable", jobs.get(key)["reason"])
        self.assertEqual(jobs.execute(key, "fixture", guarded=True), "deferred")
        deferred = jobs.get(key)
        self.assertEqual(deferred["state"], "queued")
        self.assertEqual(deferred["history"][-1]["reason"], "limits")
        self.assertEqual(jobs.execute(key, "fixture", guarded=True), "paused")
        self.assertEqual(jobs.get(key)["reason"], "OBS lag")
        self.assertFalse((jobs.root / "results" / (key+".json")).exists())
        jobs.control(key, "resume")
        reason.side_effect = None
        reason.return_value = None
        self.assertEqual(jobs.execute(key, "fixture", guarded=True), "completed")
        self.assertTrue(jobs.get(key)["guarded"])
        with patch.object(jobs, "get", return_value={"state":"queued","kind":"goat-head"}):
            with self.assertRaisesRegex(ValueError, "identity"):
                jobs.execute(key, "fixture", guarded=True)

    @patch("reviewed_dataset.features", side_effect=fixture_features)
    def test_guarded_export_digest(self, _):
        from training_jobs import exported_features
        from reviewed_dataset import save
        import json
        self.add(4,1,"Nova")
        self.add(5,2,"Cosmo")
        self.add(6,3,"Newton")
        manifest = snapshot(self.store, self.days, self.timezone)
        folder = self.store.path.parent
        save(folder/"manifest.json", manifest)
        report = folder/"similarity.json"
        vectors = extract(self.store, manifest, audit_path=report)
        save(folder/"embeddings.json", vectors)
        def read():
            return exported_features(folder, manifest, folder/"audit.json", lambda: None)
        self.assertEqual(read(), vectors)
        self.assertEqual(len(vectors), 2)
        save(folder/"embeddings.json", {})
        with self.assertRaisesRegex(ValueError, "features changed"):
            read()
        save(folder/"embeddings.json", vectors)
        save(report, json.loads(report.read_text()) | {"final":True})
        with self.assertRaisesRegex(ValueError, "Invalid export"):
            read()

    def test_versioned_membership_across_edits_and_restart(self):
        self.add(1, 1, "Cosmo", source="synthetic")
        self.add(4, 1, "Defer")
        crop = self.add(4, 2, "Nova")
        manifest = snapshot(self.store, self.days, self.timezone)
        self.assertEqual(len(manifest["samples"]), 1)
        self.assertEqual(manifest["samples"][0]["id"], crop)
        self.assertEqual(manifest, snapshot(self.store, self.days, self.timezone))
        self.store.crops.edit(crop, "Newton", 1, "2026-01-01T12:34:56Z")
        self.store = Store(self.store.path)
        corrected = snapshot(self.store, self.days, self.timezone)
        self.assertNotEqual(manifest["dataset_version"], corrected["dataset_version"])
        self.assertEqual(corrected["samples"][0]["revision"], 2)
        with self.assertRaisesRegex(ValueError, "must remain in train"):
            snapshot(self.store, {"2025-03-04": "holdout"}, self.timezone)

    @patch("training_jobs.collection_allowed", return_value=True)
    @patch("training_jobs.obs_running", return_value=False)
    def test_local_job_controls_and_validation_only(self, obs, _allowed):
        jobs = Jobs(self.store)
        config = {"minimum_similarity": .6, "margin": .10}
        self.add(4, 1, "Nova")
        self.add(4, 2, "Newton")
        with self.assertRaisesRegex(ValueError, "validation"):
            jobs.enqueue(self.days, config)
        self.add(5, 3, "Nova")
        held = self.add(6, 4, "Newton")
        key = jobs.enqueue(self.days, config)
        obs.return_value = True
        self.assertEqual(jobs.execute(key, "fixture"), "deferred")
        self.assertEqual(jobs.get(key)["state"], "queued")
        self.assertEqual(training_summary(jobs.root)["queued"], 1)
        self.assertEqual(jobs.control(key, "pause"), "paused")
        self.assertEqual(jobs.control(key, "resume"), "queued")
        obs.return_value = False
        with patch("reviewed_dataset.features", side_effect=fixture_features), \
                patch.object(self.store.crops, "image", wraps=self.store.crops.image) as reader:
            self.assertEqual(jobs.execute(key, "fixture"), "completed")
            self.assertNotIn(held, [call.args[0] for call in reader.call_args_list])
        report = self.store.experiments(jobs.get(key)["experiment"])
        self.assertEqual(report["recognition"]["split"], "validation")
        checksum = report["recognition"]["model_sha256"]
        with self.store.connect() as db:
            with self.assertRaises(ValueError):
                select(db, jobs.root, 0, key, "0"*64)
            self.assertEqual(status(db)["generation"], 0)
            chosen = select(db, jobs.root, 0, key, checksum)
            self.assertEqual(chosen["model_sha256"], checksum)
            self.assertEqual(chosen["config"], config)
            path = jobs.root / "inputs" / (key + ".json")
            path.write_text(path.read_text().replace("Nova", "Cosmo"))
            with self.assertRaises(ValueError):
                select(db, jobs.root, 1, key, checksum)
            self.assertEqual(status(db), chosen)
        self.assertEqual(training_summary(jobs.root)["completed"], 1)
        with self.assertRaises(ValueError):
            jobs.control(key, "resume")

    @patch("training_jobs.collection_allowed", return_value=True)
    @patch("training_jobs.obs_running", return_value=False)
    def test_job_interrupted_or_relabelled(self, obs, _allowed):
        jobs = Jobs(self.store)
        first = self.add(4, 1, "Cosmo")
        self.add(4, 2, "Nova")
        self.add(5, 3, "Cosmo")
        key = jobs.enqueue(self.days, {"minimum_similarity": .5, "margin": .2})
        obs.side_effect = [False, False, True]
        self.assertEqual(jobs.execute(key, "test"), "paused")
        obs.side_effect = None
        jobs.control(key, "resume")
        def cancel(*a, **kw):
            jobs.control(key, "cancel")
            return {}
        with patch("training_jobs.extract", side_effect=cancel):
            self.assertEqual(jobs.execute(key, "test"), "cancelled")
        self.assertFalse((jobs.root / "results").exists())
        key = jobs.enqueue(self.days, {"minimum_similarity": .5, "margin": .2})
        self.store.crops.edit(first, "Rowan", 1, "2026-01-01T12:34:56Z")
        with self.assertRaisesRegex(ValueError, "changed"):
            jobs.execute(key, "test")
        self.assertEqual(jobs.get(key)["state"], "failed")

    def test_validation_does_not_read_reserved_pixels(self):
        for day in (4, 5):
            self.add(day, 1, "Cosmo")
            self.add(day, 2, "Nova")
        reserved = self.add(6, 1, "Cosmo")
        manifest = snapshot(self.store, self.days, self.timezone)
        with patch("reviewed_dataset.features", side_effect=fixture_features):
            with patch.object(self.store.crops, "image", wraps=self.store.crops.image) as reader:
                inputs = extract(self.store, manifest)
                self.assertNotIn(reserved, inputs)
                self.assertEqual(reader.call_count, 4)
            final_inputs = extract(self.store, manifest, final=True)
        settings = {"minimum_similarity": 0.9, "margin": 0.1}
        result = run(manifest, inputs, settings, "test")
        self.assertNotIn("holdout", result)
        self.assertIsNone(result["validation"]["per_goat"]["Cosmo"]["detection_recall"])
        report = self.store.experiments(self.store.import_recognition(result))
        self.assertEqual(report["recognition"]["split"], "validation")
        with self.assertRaisesRegex(ValueError, "evaluation partitions"):
            run(manifest, final_inputs, settings, "test")
        final = run(manifest, final_inputs, settings, "test", final=True)
        self.assertEqual(final["holdout"]["per_goat"]["Cosmo"]["support"], 1)

    def test_unknown_recording_day_rejected_before_split_assignment(self):
        self.add(4, 1, "Newton")
        self.add(7, 1, "Cosmo")
        with self.assertRaisesRegex(ValueError, "Assign recording day"):
            snapshot(self.store, self.days, self.timezone)
        manifest = snapshot(self.store, {"2025-03-04": "holdout", "2025-03-07": "train"}, self.timezone)
        self.assertEqual(len(manifest["samples"]), 2)

    def test_recovery_copy_survives_stale_export_and_low_disk(self):
        self.store.config["reserve_bytes"] = 0
        crop = self.add(4, 1, "Newton")
        manifest = snapshot(self.store, self.days, self.timezone)
        path = backup(self.store, manifest)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.store.crops.edit(crop, "Nova", 1, "2026-01-01T12:34:56Z")
        with self.assertRaisesRegex(ValueError, "differs"):
            backup(self.store, manifest)
        newer = snapshot(self.store, self.days, self.timezone)
        with patch("reviewed_dataset.shutil.disk_usage") as usage:
            usage.return_value.free = 1
            with self.assertRaisesRegex(OSError, "reserve"):
                backup(self.store, newer)
        self.assertEqual(snapshot(Store(path), self.days, self.timezone), manifest)
        self.assertEqual(backup(self.store, newer), path)
        self.assertEqual(snapshot(Store(path), self.days, self.timezone), newer)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_backup_rejects_changed_eligibility_without_label_edits(self):
        self.store.config["reserve_bytes"] = 0
        self.add(4, 1, "Newton")
        manifest = snapshot(self.store, self.days, self.timezone)
        path = backup(self.store, manifest)
        original = path.read_bytes()
        self.add(4, 2, "Newton")
        with self.assertRaisesRegex(ValueError, "membership differs"):
            backup(self.store, manifest)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_duplicate_identity_in_one_frame_withheld_until_corrected(self):
        first = self.add(4, 1, "Nova")
        second = self.add(4, 2, "Nova")
        valid = self.add(4, 3, "Cosmo")
        other_day = self.add(5, 2, "Nova")
        self.add(4, 4, "Unknown")
        self.add(4, 5, "Unknown")
        summary = self.store.crops.summary(("Nova", "Cosmo"), 10000, 0)
        self.assertEqual(summary["held"], 2)
        self.assertEqual(summary["goats"]["Nova"]["verified"], 1)
        self.assertEqual(set(summary["conflicts"][0]["ids"]), {first, second})
        export = self.store.crops.export()["samples"]
        self.assertEqual({s["id"] for s in export if not s["training_eligible"]}, {first, second})
        samples = snapshot(self.store, self.days, self.timezone)["samples"]
        self.assertEqual({s["id"] for s in samples if s["label"] != "Unknown"}, {valid, other_day})
        self.store.crops.edit(second, "Rowan", 1, "2026-01-01T12:34:56Z")
        self.assertEqual(len(snapshot(self.store, self.days, self.timezone)["samples"]), 6)
        self.assertEqual(self.store.crops.summary(("Nova", "Cosmo", "Rowan"), 10000, 0)["held"], 0)

    def test_empty_scene_session_is_frozen_without_identity(self):
        self.add(4, 1, "Nova")
        with self.store.connect() as db:
            db.execute("CREATE TABLE scene_reviews(session, revision, record)")
            db.execute("""INSERT INTO scene_reviews VALUES ('empty',1,
                       '{"state":"empty","received":"2025-03-06T03:30:00Z"}')""")
        result = snapshot(self.store, self.days, self.timezone)
        self.assertEqual(len(result["samples"]), 1)
        with self.store.connect() as db:
            role = db.execute("SELECT split FROM dataset_roles WHERE identifier='empty'").fetchone()
            self.assertEqual(role[0], "validation")
        with self.assertRaisesRegex(ValueError, "must remain"):
            snapshot(self.store, {**self.days, "2025-03-05": "train"}, self.timezone)
