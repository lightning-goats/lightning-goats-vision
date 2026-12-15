from email.message import Message
from datetime import UTC, datetime, timedelta
import json
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import os
from pathlib import Path
import tempfile
import time
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from dashboard import Store, dispatch
from recognition_demo import png


@skipUnless(find_spec("PIL"), "Install detector.lock for JPEG support")
class SnapshotTest(TestCase):
    def setUp(self):
        from PIL import Image

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.config = {"channel": 13, "user": "test", "reserve_bytes": 1024}
        encoded = BytesIO()
        Image.new("RGB", (64, 36), "teal").save(encoded, "JPEG")
        self.data = encoded.getvalue()
        self.client = Mock()
        self.response = self.client.getresponse.return_value
        self.response.headers = Message()
        self.response.headers["Content-Type"] = "image/jpeg"
        self.response.status = 200
        self.response.read.return_value = self.data
        client = patch("instar.connection", return_value=self.client)
        client.start()
        self.addCleanup(client.stop)

    def test_one_read_no_password_in_path_and_no_duplicate(self):
        from instar import capture
        result = capture(self.config, b"mock-password", self.folder)
        self.assertEqual((result["width"], result["height"]), (64, 36))
        self.assertFalse(result["duplicate"])
        self.client.request.assert_called_once()
        self.assertEqual(self.client.request.call_args.args, ("GET", "/snap.cgi?chn=13"))
        self.assertTrue(capture(self.config, b"mock-password", self.folder)["duplicate"])
        self.assertEqual(len(list(self.folder.glob("instar-*.jpg"))), 1)
        self.assertTrue((self.folder / "latest-preview.jpg").exists())

    def test_invalid_input_never_saved(self):
        from instar import capture, Unavailable
        for status in (401, 403, 302):
            self.response.status = status
            with self.assertRaises(Unavailable):
                capture(self.config, b"x", self.folder)
        self.response.status = 200
        self.response.read.return_value = b"invalid JPEG"
        with self.assertRaises(Unavailable):
            capture(self.config, b"x", self.folder)
        self.assertFalse(list(self.folder.iterdir()))

    def test_dashboard_only_serves_the_matching_fresh_preview(self):
        from instar import capture
        store = Store(self.folder / "test.sqlite3")
        folder = self.folder / "recordings" / "instar"
        result = capture(self.config, b"mock-password", folder)
        status = self.folder / "instar-status.json"
        result.update(state="received", password="mock-password", host="example")
        status.write_text(json.dumps(result))
        code, _, summary = dispatch(store, "GET", "/api/camera")
        self.assertEqual(code, 200)
        self.assertNotIn(b"password", summary)
        self.assertNotIn(b"host", summary)
        url = "/api/camera/preview"
        self.assertEqual(dispatch(store, "GET", url)[:2], (200, "image/jpeg"))
        self.assertEqual(dispatch(store, "POST", url)[0], 404)
        result["received_utc"] = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
        status.write_text(json.dumps(result))
        self.assertEqual(dispatch(store, "GET", url)[0], 404)
        result.update(received_utc=datetime.now(UTC).isoformat(), preview="wrong")
        status.write_text(json.dumps(result))
        self.assertEqual(dispatch(store, "GET", url)[0], 404)

    def test_cleanup_preserves_unmanaged_files_and_stops_before_quota(self):
        from instar import capture, remaining_space, Unavailable
        old = time.time() - 8 * 86400
        managed = self.folder / f"instar-20250301T010101000000Z-13-{sha256(self.data).hexdigest()}.jpg"
        unrelated = self.folder / "instar-original.jpg"
        for file in (managed, unrelated):
            file.write_bytes(self.data)
            os.utime(file, (old, old))
        remaining_space(self.folder, self.config)
        self.assertFalse(managed.exists())
        self.assertTrue(unrelated.exists())
        for limits in ({"snapshot_quota_bytes": 1}, {"reserve_bytes": 2**60}):
            with self.assertRaisesRegex(Unavailable, "reserve"):
                capture(self.config | limits, b"x", self.folder)
        self.client.request.assert_not_called()

    def test_early_timer_does_not_issue_another_request(self):
        import instar
        config = self.folder / "instar.json"
        config.write_text(json.dumps(self.config))
        (self.folder / "config.json").write_text(json.dumps({"database": "test.db"}))
        password = self.folder / "test-only"
        password.write_bytes(b"test")
        password.chmod(0o600)
        status = self.folder / "status.json"
        previous = {"state": "received", "received_utc": datetime.now(UTC).isoformat()}
        status.write_text(json.dumps(previous))
        with patch.multiple(instar, ROOT=self.folder, SETTINGS=config, STATUS=status,
                            FOLDER=self.folder, PASSWORD=password), patch("builtins.print"), \
                patch("sys.argv", ["instar.py", "--scheduled"]), \
                patch("instar.collection_allowed", return_value=True), patch("instar.defer_reason") as wait:
            instar.main()
        wait.assert_not_called()
        self.client.request.assert_not_called()
        self.assertEqual(json.loads(status.read_text()), previous)

    @patch("instar.collection_allowed", return_value=True)
    def test_expiry_without_camera_access_and_prune_keeps_receipt(self, allowed):
        import instar
        config = self.folder / "instar.json"
        config.write_text(json.dumps(self.config))
        (self.folder / "config.json").write_text(json.dumps({"database": "test.db"}))
        folder = self.folder / "recordings"
        folder.mkdir()
        digest = sha256(self.data).hexdigest()
        expired = folder / f"instar-20250301T010101000000Z-13-{digest}.jpg"
        modified = folder / f"instar-20250302T010101000000Z-13-{digest}.jpg"
        recent = folder / f"instar-20250303T010101000000Z-13-{digest}.jpg"
        link = folder / f"instar-20250304T010101000000Z-13-{digest}.jpg"
        old = time.time() - 8 * 86400
        for file in (expired, modified, folder / "latest-preview.jpg"):
            file.write_bytes(b"user change" if file == modified else self.data)
            os.utime(file, (old, old))
        recent.write_bytes(self.data)
        link.symlink_to(recent)
        status = self.folder / "status.json"
        with patch.multiple(instar, ROOT=self.folder, SETTINGS=config, STATUS=status, FOLDER=folder,
                            PASSWORD=self.folder / "missing"), patch("builtins.print"):
            with patch("sys.argv", ["instar.py", "--scheduled"]):
                instar.main()
            receipt = json.loads(status.read_text())
            self.assertEqual(receipt["state"], "deferred")
            self.assertEqual(receipt["expired_snapshots"], 1)
            self.assertEqual(receipt["reclaimed_bytes"], len(self.data))
            self.assertEqual(receipt["snapshot_count"], 2)
            self.assertFalse(expired.exists())
            self.assertFalse((folder / "latest-preview.jpg").exists())
            self.assertEqual(modified.read_bytes(), b"user change")
            self.assertTrue(link.is_symlink())
            self.assertEqual(recent.read_bytes(), self.data)
            with patch("sys.argv", ["instar.py", "--prune"]):
                instar.main()
            self.assertEqual(json.loads(status.read_text()), receipt)
        self.client.request.assert_not_called()


class QueueRetentionTest(TestCase):
    def test_expire_only_untouched_automated_proposals(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / "test.sqlite3")
            when = "2025-01-01T10:00:00Z"
            meta = {"source": "approved-recording", "origin": "instar-snapshot",
                    "track": "a", "session": "1", "captured_utc": when, "queued_utc": when}
            a, b, c, d = [store.crops.add(
                png((i, 0, 80)), meta if i < 4 else meta | {"origin": "manual"}, 100000, 0,
                context=png((2, 3, 4)))[0] for i in range(1, 5)]
            store.crops.edit(b, "Defer", 0, when)
            store.crops.edit(c, "Newton", 0, when)
            self.assertEqual(store.crops.expire_camera_crops(), 1)
            self.assertIsNone(store.crops.review(a))
            self.assertIsNone(store.crops.image(a, context=True))
            for crop in (b, c, d):
                self.assertIsNotNone(store.crops.review(crop))
                self.assertIsNotNone(store.crops.image(crop, context=True))

class CaptureThermalTest(TestCase):
    @patch("host_pressure.time.sleep")
    def test_skip_hot_system_and_require_recovery(self, sleep):
        from host_pressure import defer_reason
        cool = {"cpu_c": 80, "critical_c": 100, "throttle_total": 0}
        hot = cool | {"cpu_c": 96}
        with patch("host_pressure.cpu_state", return_value=hot):
            self.assertEqual(defer_reason(), "CPU near thermal limit")
        with patch("host_pressure.cpu_state", return_value=None):
            self.assertEqual(defer_reason(), "CPU temperature unavailable")
        with patch("host_pressure.cpu_state", return_value=cool | {"throttle_total": None}):
            self.assertEqual(defer_reason(), "CPU throttle counters unavailable")
        with patch("host_pressure.cpu_state", side_effect=[hot] + [cool] * 6):
            self.assertIsNone(defer_reason(max_wait=6))
        with patch("host_pressure.cpu_state", side_effect=[cool] * 5 + [cool | {"throttle_total": 1}]):
            self.assertEqual(defer_reason(), "CPU throttling detected")
