import json
from pathlib import Path
import tempfile
import unittest

from overlay import MAX_SNAPSHOT, read_snapshot, synthetic_snapshot


class OverlayTest(unittest.TestCase):
    def test_demo_snapshots_and_missing_frames(self):
        packet = synthetic_snapshot("epoch", 1000, 8, 0.8)
        self.assertEqual((packet["version"], packet["seq"], packet["frame_ms"]), (1, 8, 1800))
        self.assertTrue(packet["simulated"])
        self.assertEqual(len(packet["tracks"]), 5)
        self.assertEqual(packet["expires_ms"] - packet["frame_ms"], 650)
        for elapsed in (13.0, 17.0):
            self.assertEqual(synthetic_snapshot("epoch", 1000, 100, elapsed)["tracks"], [])

    def test_snapshot_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            self.assertEqual(read_snapshot(None), b"")
            self.assertEqual(read_snapshot(path), b"")
            for invalid in (b"{", b"[]", b'{"simulated":true}', b" " * MAX_SNAPSHOT + b"{}"):
                path.write_bytes(invalid)
                self.assertEqual(read_snapshot(path), b"")
            packet = json.dumps({"simulated": False, "tracks": []}).encode()
            path.write_bytes(packet)
            self.assertEqual(read_snapshot(path), packet)
