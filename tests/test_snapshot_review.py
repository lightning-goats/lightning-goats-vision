from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from dashboard import Store

available = all(find_spec(name) for name in ("PIL", "numpy", "onnxruntime"))


@unittest.skipUnless(available, "Install detector.lock for camera sample intake tests")
class IntakeTest(unittest.TestCase):
    def test_scheduled_import_skips_extra_timer_during_stream(self):
        from datetime import UTC, datetime, timedelta
        import snapshot_review as worker
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "status.json"
            now = datetime.now(UTC)
            path.write_text('{"state":"processed","updated":"' + now.isoformat() + '"}')
            self.assertTrue(worker.recent_success(path, now + timedelta(seconds=599)))
            self.assertFalse(worker.recent_success(path, now + timedelta(seconds=600)))
            with patch.object(worker, "STATUS", path), patch.object(worker, "Store") as store, \
                    patch.object(worker, "collection_allowed", return_value=True), \
                    patch.object(worker, "obs_running", return_value=True), patch("builtins.print"), \
                    patch("sys.argv", ["snapshot_review.py", "--scheduled"]):
                worker.main()
                store.assert_not_called()

    def test_active_obs_permits_one_guarded_gpu_image_newest_first(self):
        import snapshot_review as worker
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "test.json"
            config.write_text('{"database":"unused","channel":13}')
            model = Mock(trace={"convolutions": {"CUDAExecutionProvider": 7}})
            guard = Mock(initial={"free_mib": 3200}, minimum_free=2800)
            old = Path(folder) / "old.jpg"
            new = Path(folder) / "new.jpg"
            for path in (old, new):
                path.touch()
            with patch.object(worker, "SETTINGS", config), patch.object(worker, "STATUS", Path(folder)/"missing"), \
                    patch.object(worker, "Store"), \
                    patch.object(worker, "collection_allowed", return_value=True), \
                    patch.object(worker, "obs_running", return_value=True), \
                    patch.object(worker, "pending", return_value=[old,new]), \
                    patch.object(worker, "SnapshotGuard", return_value=guard), \
                    patch("detection.Detector", return_value=model) as factory, \
                    patch.object(worker, "process", return_value={"inserted": 3, "proposals": 4,
                                 "inference_ms": 150, "forward_ms": [30, 10, 10, 10, 10]}) as process, \
                    patch("builtins.print"), patch.object(worker, "status") as status, \
                    patch("sys.argv", ["snapshot_review.py","--config",str(config),"--scheduled","--limit","6"]):
                worker.main()
                self.assertEqual(factory.call_args.kwargs, {"backend":"cuda","snapshot_guard":guard})
                process.assert_called_once()
                self.assertEqual(process.call_args.args[1], new)
                self.assertEqual(status.call_args.kwargs["sampled_vram_mib"], 400)
                self.assertEqual(status.call_args.kwargs["forward_ms"], 70)
                self.assertEqual(status.call_args.kwargs["proposals"], 4)

    def test_guard_allows_hot_but_stable_cpu_and_checks_every_pass(self):
        import snapshot_review as worker
        stable = {"cpu_c": 96, "critical_c": 100, "throttle_total": 20}
        gpu = {"name": "GTX 1050 Ti", "sm": "6.1", "gpu_c": 75,
               "busy_pct": 10, "encoder_pct": 12, "free_mib": 3550}
        with patch("host_pressure.time.sleep"), patch("host_pressure.cpu_state", return_value=stable) as cpu, \
                patch("snapshot_review.telemetry", return_value=gpu) as read, \
                patch("snapshot_review.collection_allowed", return_value=True), \
                patch("pascal_probe.collection_allowed", return_value=True):
            guard = worker.SnapshotGuard()
            guard()
            guard()
            self.assertEqual(read.call_count, 2)
            for change in ({"free_mib": 1000}, {"gpu_c": 82}, {"busy_pct": 99}, {"encoder_pct": 90}):
                read.return_value = gpu | change
                with self.assertRaisesRegex(worker.Deferred, "GPU"):
                    guard()
            cpu.return_value = stable | {"cpu_c": 99}
            with self.assertRaisesRegex(worker.Deferred, "thermal"):
                guard()
            cpu.side_effect = [stable | {"throttle_total": n} for n in range(13)]
            with self.assertRaisesRegex(worker.Deferred, "thermal"):
                guard()

    @patch("snapshot_review.cutoff",return_value=0)
    def test_import_idempotent_and_queued_as_unlabelled(self, oldest):
        from PIL import Image
        from detection import Proposal
        from snapshot_review import pending, process

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            store = Store(folder / "review.db", {"reserve_bytes": 1024})
            encoded = BytesIO()
            Image.new("RGB", (320, 180), "olive").save(encoded, "JPEG")
            raw = encoded.getvalue()
            path = folder / f"instar-20260101T100000000000Z-13-{sha256(raw).hexdigest()}.jpg"
            path.write_bytes(raw)
            model = Mock(category="animal", checksum="test", backend="cuda", trace={"nodes": {}},
                         forward_ms=[123, 45, 45, 44, 46])
            def detect(image, *, view_log, **options):
                if view_log is not None:
                    view_log.extend([dict(region=[0,0,320,180],predictions=[],truncated=False)]*5)
                return [Proposal((15, 10, 145, 115), .86),Proposal((180, 10, 290, 115), .31)]
            model.detect.side_effect = detect
            self.assertEqual(pending(store, folder, 11), [])
            self.assertEqual(pending(store, folder, 13), [path])
            oldest.return_value = 2**40
            self.assertEqual(pending(store, folder, 13), [])
            with self.assertRaises(ValueError):
                process(store, path, model, threshold=.4)
            model.detect.assert_not_called()
            oldest.return_value = 0
            calendar = folder / "recording-days.json"
            calendar.write_text('{"2026-01-01":"train"}')
            saved = process(store, path, model, threshold=.4)
            self.assertEqual(len(saved["views"]),5)
            with store.connect() as db:
                self.assertEqual(db.execute("SELECT split FROM dataset_roles WHERE identifier=?",
                                            (sha256(raw).hexdigest(),)).fetchone()[0],"train")
            calendar.write_text('{"2026-01-01":"validation"}')
            with self.assertRaisesRegex(ValueError,"must remain"):
                process(store, path, model, threshold=.4)
            calendar.unlink()
            self.assertEqual(saved["inserted"], 1)
            model.detect.assert_called_once()
            self.assertEqual(model.detect.call_args.kwargs["threshold"], .30)
            self.assertEqual(saved["proposals"], 1)
            self.assertEqual(saved["comparison"], {"threshold": .3, "truncated": False,
                             "extra": [{"box": (180, 10, 290, 115), "score": .31}]})
            self.assertEqual(saved["forward_ms"], model.forward_ms)
            self.assertEqual(saved["detections"], [{"box": (15, 10, 145, 115), "score": .86}])
            self.assertEqual(pending(store, folder, 13), [])
            item, = store.crops.page(status="pending")
            self.assertIsNone(item["label"])
            self.assertEqual(item["provenance"]["channel"], 13)
            self.assertEqual(item["provenance"]["backend"], "cuda")
            self.assertIsNotNone(store.crops.image(item["id"], context=True))
            store.crops.edit(item["id"], "Unknown", 0, "2026-01-01T13:00:00Z")
            repeat = process(store, path, model, threshold=.4)
            self.assertEqual(repeat["inserted"], 0)
            self.assertNotIn("views",repeat)
            self.assertEqual(store.crops.review(item["id"])["label"], "Unknown")
            path.write_bytes(b"incorrect source")
            with self.assertRaisesRegex(ValueError, "digest"):
                process(store, path, model, threshold=.4)
