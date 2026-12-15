from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from camera_profiles import video_fields
from profile_trial import cadence, check, profile_url, StopTrial


class ProfileTests(TestCase):
    def test_parse_video_only_and_keep_missing_dimensions_unavailable(self):
        sdp = "v=0\nm=video 0 RTP/AVP 96\na=rtpmap:96 H264/90000\n"
        self.assertEqual(video_fields(sdp), dict(codec="H264", width=None, height=None, fps=None))
        fields = video_fields(sdp+"a=framesize:96 1280-720\na=framerate:29.97\n"
                              "m=audio 0 RTP/AVP 97\na=framerate:8\na=control:private")
        self.assertEqual(fields, dict(codec="H264", width=1280, height=720, fps=29.97))
        with self.assertRaises(ValueError):
            video_fields("m=audio 0 RTP/AVP 97")

    @skipUnless(find_spec("PIL"), "Needs the camera environment")
    def test_profile_selection_and_account_encoding(self):
        config = {"host": "192.168.10.2", "user": "test/user"}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture"
            path.write_bytes(b"example!:/")
            path.chmod(0o600)
            self.assertEqual(profile_url(config, 13, path),
                             "rtsp://test%2Fuser:example%21%3A%2F@192.168.10.2:554/livestream/13")
            for change, channel in [({"host": "example.com"}, 13), ({"host": "198.51.100.4"}, 12),
                                    ({"rtsp_port": -1}, 11), ({}, 14)]:
                with self.assertRaises(ValueError):
                    profile_url(config | change, channel, path)
            path.chmod(0o644)
            with self.assertRaises(ValueError):
                profile_url(config, 12, path)

    def test_timestamp_cadence_and_abort_conditions(self):
        self.assertEqual(cadence([i/25 for i in range(26)] + [.88])["observed_fps"], 25)
        with self.assertRaises(StopTrial):
            cadence([.01]*12)
        row = dict(active=True, fps=30, reconnecting=False, duration_ms=100, settings_id="scene",
                   rendering_missed=1, encoding_skipped=2, network_dropped=10)
        check(row, row)
        for change in ({"fps": 28}, {"duration_ms": 0}, {"settings_id": "other"},
                       {"network_dropped": 11}, {"encoding_skipped": 3}, {"rendering_missed": 2},
                       {"reconnecting": True}, {"active": False}):
            with self.assertRaises(StopTrial):
                check(row | change, row)
