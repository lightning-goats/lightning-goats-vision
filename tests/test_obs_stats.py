import json
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch
from contextlib import nullcontext, redirect_stdout
from io import StringIO

from broadcast_window import latest, window, public_stats
from dashboard import Store, dispatch
from obs_stats import identify, publish, read, sample, READS
from obs_experiment import collect, paired, fit_pair, rehearsal_pair
from obs_geometry import geometry, layer


def fixture():
    now = datetime.now(UTC)
    return [dict(utc=(now-timedelta(seconds=10-i*5)).isoformat(), fps=30, render_ms=2.5,
                 active=True, reconnecting=False, duration_ms=10000+i*5000,
                 settings_id="local", obs_start=["1"], rendering_missed=i, rendering_total=150*(i+1),
                 encoding_skipped=0, encoding_total=150*(i+1), network_dropped=2*i,
                 network_total=150*(i+1)) for i in range(3)]


class ObserveTest(TestCase):
    def test_private_recorder_creates_exclusive_file_and_stops_on_disable(self):
        with tempfile.TemporaryDirectory() as root, patch.multiple(
                "obs_experiment",ROOT=Path(root),connection=lambda:nullcontext(None),
                sample=lambda ws:fixture()[0],obs_processes=lambda:[],cpu_state=lambda:{},
                telemetry=lambda:{}), patch("obs_experiment.subprocess.check_output",return_value="inactive"), \
                patch("obs_experiment.shutil.disk_usage",return_value=Mock(free=2**40)), \
                patch("obs_experiment.collection_allowed",side_effect=[True,True,False]), \
                patch("obs_experiment.time.sleep"), redirect_stdout(StringIO()):
            collect(3)
            file, = Path(root,"local").glob("obs-window-*.jsonl")
            self.assertEqual(file.stat().st_mode & 0o777,0o600)
            row, = file.read_text().splitlines()
            self.assertEqual(json.loads(row)["tick"],0)

    def test_preview_geometry_filters_private_fields_and_rejects_unmeasured_transforms(self):
        transform = dict(sourceWidth=1920, sourceHeight=1080, width=1920, height=1080,
                         positionX=0, positionY=0, scaleX=1, scaleY=1, rotation=0, alignment=5,
                         cropLeft=0, cropRight=0, cropTop=0, cropBottom=0, boundsType="OBS_BOUNDS_NONE")
        item = dict(sceneItemTransform=transform, sceneItemEnabled=True,
                    inputKind="ffmpeg_source", sourceName="private")
        self.assertIsNone(layer(item | {"sceneItemEnabled": False}))
        video = layer(item)
        self.assertNotIn("private", json.dumps(video))
        report = dict(canvas=[1920, 1080], output=[1920, 1080], layers=[video])
        self.assertEqual(geometry(report)["crop"], [0, 0, 1, 1])
        for change in ({"scaleX": -1}, {"rotation": 90}, {"cropRight": 1}, {"positionX": 20}):
            with self.assertRaises(ValueError):
                geometry(report | {"layers": [video | change]})
        with self.assertRaises(ValueError):
            geometry(report | {"layers": [video, video]})

    def test_matched_windows_reject_overlap_and_discontinuity_in_gap(self):
        start = datetime.now(UTC)
        rows = []
        for i in range(8):
            row = fixture()[0] | {"duration_ms": 5000*i, "tick": i, "obs_start": ["10"],
                    "utc": (start + timedelta(seconds=i*5)).isoformat(),
                    "snapshots": "inactive", "review-import": "activating" if i == 6 else "inactive",
                    "cpu": {"cpu_c": 90, "throttle_total": i},
                    "gpu": {"busy_pct": 10, "gpu_c": 75, "encoder_pct": 15, "free_mib": 3300}}
            for field in ("rendering_total", "encoding_total", "network_total"):
                row[field] = 150*(i+1)
            rows.append(row)
        job = {"guarded": True, "history": [
            {"state":"running", "updated":rows[5]["utc"]},
            {"state":"completed", "updated":rows[6]["utc"]}]}
        with self.assertRaises(ValueError):
            fit_pair(rows, job, 2)
        idle = [r | {"review-import":"inactive"} for r in rows]
        run_start = start + timedelta(seconds=21)
        run_end = start + timedelta(seconds=33)
        data = rehearsal_pair(idle,run_start,run_end,2)
        self.assertEqual(data["ticks"],[1,4,7])
        self.assertEqual(data["initial"]["candidate_duration_s"],10)
        self.assertEqual(data["whole"]["candidate_duration_s"],15)
        for incomplete in (rows,idle[:-1],idle[2:]):
            with self.assertRaises(ValueError):
                rehearsal_pair(incomplete,run_start,run_end,2)
        self.assertEqual(fit_pair(idle, job, 2)["candidate"]["duration_s"], 10)
        with self.assertRaises(ValueError):
            fit_pair(idle[:-1], job, 2)
        with self.assertRaises(ValueError):
            fit_pair(idle, job | {"guarded":False}, 2)
        rows[7]["encoding_skipped"] = 1
        result = paired(rows, 0, 5, 2, "review-import")
        self.assertFalse(result["metrics"]["encoding_lag"]["within_initial_lag_target"])
        self.assertEqual(result["candidate_host"]["throttle_intervals"], 2)
        for index, change in [(0, {"snapshots": "activating"}), (4, {"reconnecting": True}),
                              (4, {"obs_start": ["11"]}), (6, {"snapshots": "activating"}),
                              (6, {"review-import": "inactive"}), (7, {"review-import": "activating"})]:
            trial = rows.copy()
            trial[index] = trial[index] | change
            with self.assertRaises(ValueError):
                paired(trial, 0, 5, 2, "review-import")

    def test_only_read_requests_and_separate_metrics(self):
        stream = Mock()
        stream.recv.side_effect = [json.dumps({"op": 0, "d": {"rpcVersion": 1,
                                  "authentication": {"challenge": "sample", "salt": "example"}}}),
                                   '{"op":2,"d":{"negotiatedRpcVersion":1}}']
        identify(stream, "demo-password")
        payload = stream.send.call_args.args[0]
        self.assertEqual(json.loads(payload)["d"]["eventSubscriptions"], 0)
        self.assertNotIn("demo-password", payload)
        stream.reset_mock()
        for invalid in ("SetCurrentProgramScene", "StopStream", "GetStreamServiceSettings"):
            with self.assertRaises(ValueError):
                read(stream, invalid)
        stream.send.assert_not_called()
        replies = [{"activeFps": 30, "averageFrameRenderTime": 4, "renderSkippedFrames": 1,
                    "renderTotalFrames": 900, "outputSkippedFrames": 4, "outputTotalFrames": 899},
                   {"outputActive": True, "outputReconnecting": False, "outputDuration": 29000,
                    "outputSkippedFrames": 7, "outputTotalFrames": 890},
                   {"sceneUuid": "private-id", "sceneName": "private-name"}, {"fpsNumerator": 30}]
        stream.recv.side_effect = [json.dumps({"op": 7, "d": {"requestType": name, "requestId": "1",
            "requestStatus": {"result": True}, "responseData": reply}}) for name, reply in zip(READS, replies)]
        with patch("obs_stats.time.monotonic_ns", return_value=1):
            report = sample(stream)
        self.assertEqual([json.loads(c.args[0])["d"]["requestType"] for c in stream.send.call_args_list],
                         ["GetStats", "GetStreamStatus", "GetCurrentProgramScene", "GetVideoSettings"])
        self.assertEqual((report["rendering_missed"], report["encoding_skipped"], report["network_dropped"]),
                         (1, 4, 7))
        self.assertNotIn("private", json.dumps(report))

    def test_interruptions_and_counter_resets_discard_window(self):
        for change in ({"settings_id": "changed"}, {"obs_start": ["2"]}, {"rendering_total": 0},
                       {"encoding_skipped": 2}, {"network_dropped": -2}, {"duration_ms": 200},
                       {"reconnecting": True}, {"active": False}):
            rows = fixture()
            rows[1].update(change)
            with self.assertRaises(ValueError):
                window(rows)
            self.assertEqual(latest(rows)["state"], "warming up")
            self.assertEqual(len(rows), 1)
        rows = fixture()
        rows[-1]["reconnecting"] = True
        self.assertEqual(latest(rows)["state"], "reconnecting")
        self.assertEqual(rows, [])

    def test_dashboard_reads_only_bounded_fresh_counters(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / "dashboard.sqlite3")
            file = store.path.parent / "obs-counters.json"
            self.assertEqual(public_stats(file)["state"], "unavailable")
            summary = latest(fixture())
            self.assertEqual(summary["duration_s"], 10)
            self.assertEqual(summary["metrics"]["network_drops"], {"count": 4, "total": 300})
            publish(summary | {"private": "never"}, file)
            self.assertEqual(public_stats(file), summary)
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)
            self.assertEqual(json.loads(dispatch(store, "GET", "/api/broadcast")[2]), summary)
            self.assertNotEqual(dispatch(store, "POST", "/api/broadcast")[0], 200)
            publish(summary | {"updated": "2025-01-01T00:00:00Z"}, file)
            self.assertEqual(public_stats(file)["state"], "stale")
            summary["metrics"]["encoding_lag"]["count"] = 9999
            publish(summary, file)
            self.assertEqual(public_stats(file)["state"], "unavailable")
            file.write_bytes(b" " * 5000)
            self.assertEqual(public_stats(file)["state"], "unavailable")
