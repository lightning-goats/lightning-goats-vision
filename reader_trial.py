"""Paired OBS baseline and bounded channel 13 hardware decode trial. No image archive."""

import argparse
from collections import deque
from datetime import datetime, UTC
import json
import math
from pathlib import Path
import threading
import time

from broadcast_window import window
from compare_broadcast import compare
from host_pressure import cpu_state, defer_reason
from obs_stats import connection, sample
from pascal_probe import telemetry, check_headroom
from profile_trial import StopTrial, available, check, profile_url
from vision_control import collection_allowed
from shadow_runtime import Governor, MODES, publish
from reader_recovery import attempts

LOCAL = Path(__file__).resolve().parent / "local"


class CameraLoss(StopTrial):
    """Only reader failures may be considered for a new measurement window."""


class Feed:
    """Only the most recent decoded frame is eligible for consumption."""
    def __init__(self):
        self.latest = deque(maxlen=1)
        self.stop = threading.Event()
        self.error = None
        self.count = 0
        self.first = None
        self.start = None
        self.max_drift = 0.
        self.last_pts = None
        self.hardware = False
        self.unstamped = 0

    def timestamped(self, frame):
        if frame.pts is not None and frame.time_base is not None:
            return True
        self.unstamped += 1
        if self.count or self.unstamped > 5:
            raise StopTrial("Missing video timestamp")
        return False

    def accept(self, frame, now, pts):
        if not math.isfinite(pts) or not math.isfinite(now) or (self.latest and now < self.latest[0][0]):
            raise StopTrial("Invalid frame clock")
        if self.last_pts is not None and (pts <= self.last_pts or pts-self.last_pts > .5):
            raise StopTrial("Timestamp discontinuity")
        if self.first is None:
            self.first = now
            self.start = pts
        # Includes the initial decoder burst. Positive drift measures accumulating delay.
        drift = now-self.first - (pts-self.start)
        self.min_drift = min(getattr(self, "min_drift", 0.), drift)
        self.max_drift = max(self.max_drift, drift-self.min_drift)
        if self.max_drift > .65:
            raise StopTrial("Decoder falling behind")
        self.last_pts = pts
        self.count += 1
        self.latest.append((now, self.count, frame))

    def run(self):
        try:
            import av
            from av.codec.hwaccel import HWAccel
            from instar import SETTINGS, PASSWORD
            av.logging.set_level(av.logging.PANIC)
            url = profile_url(json.loads(SETTINGS.read_text()), 13, PASSWORD)
            options = {"rtsp_transport": "tcp", "allowed_media_types": "video",
                       "analyzeduration": "900000", "probesize": "2000000",
                       "protocol_whitelist": "rtsp,tcp"}
            if self.stop.is_set() or not collection_allowed():
                return
            with av.open(url, format="rtsp", timeout=(3., 2.), options=options,
                         hwaccel=HWAccel("cuda", allow_software_fallback=False)) as source:
                if len(source.streams.video) != 1 or len(source.streams.audio):
                    raise StopTrial("Unexpected stream layout")
                codec = source.streams.video[0].codec_context
                if codec.name != "h264" or (codec.width, codec.height) != (1280, 720):
                    raise StopTrial("Unexpected channel format")
                codec.thread_count = 1
                for frame in source.decode(video=0):
                    if self.stop.is_set():
                        return
                    if not codec.is_hwaccel:
                        raise StopTrial("Hardware decode unavailable")
                    if (frame.width, frame.height) != (1280, 720):
                        raise StopTrial("Decoded dimensions changed")
                    self.hardware = True
                    if not self.timestamped(frame):
                        continue
                    self.accept(frame, time.monotonic(), float(frame.pts * frame.time_base))
                raise StopTrial("Video ended")
        except StopTrial as reason:
            self.error = str(reason)
        except Exception as reason:
            # Never include exception text containing the input URL.
            self.error = type(reason).__name__


def guard(rows, reading):
    check(reading, rows[0] if rows else None)
    state = reading["cpu"]
    if not state or state["throttle_total"] is None:
        raise StopTrial("Missing CPU telemetry")
    if state["cpu_c"] >= state["critical_c"] and rows and rows[-1]["cpu"]["cpu_c"] >= state["critical_c"]:
        raise StopTrial("Persistent critical CPU temperature")
    gpu = reading["gpu"]
    check_headroom(gpu)
    if rows and rows[0]["gpu"]["free_mib"] - gpu["free_mib"] > 2048:
        raise StopTrial("GPU memory budget exceeded")


def phase(ws, rows, phase_name, seconds, feed=None, consumer=None):
    start = time.monotonic()
    initial = len(rows)
    governor = Governor() if consumer and phase_name == "reader" else None
    for i in range(seconds//2 + 1):
        time.sleep(max(0, start + 2*i - time.monotonic()))
        available()
        row = sample(ws)
        row.update(phase=phase_name, cpu=cpu_state(), gpu=telemetry())
        try:
            guard(rows, row)
        except Exception:
            rows.append(row)
            raise
        if not governor:
            publish(phase="decoder only" if phase_name == "reader" else phase_name)
        if feed:
            if feed.error:
                raise CameraLoss(feed.error)
            if feed.latest:
                stamp, count, _ = feed.latest[0]
                row.update(decoded=count, age_ms=round((time.monotonic()-stamp)*1000, 1))
                if row["age_ms"] > 500:
                    raise CameraLoss("No fresh frame")
            elif phase_name != "warmup" or i >= 3:
                raise CameraLoss("No video after startup")
        try:
            if consumer:
                if consumer.error:
                    raise StopTrial(consumer.error)
                consumer.checked = time.monotonic()
                if governor:
                    policy = governor.observe(consumer.checked, row)
                    consumer.policy = policy
                    row.update(pacing=MODES[policy.stage], cause=policy.reason)
                    publish(policy, consumer)
                if phase_name == "reader" and i == 0:
                    consumer.until = start + seconds
                    consumer.enabled.set()
                if phase_name == "reader" and i == seconds//2:
                    consumer.enabled.clear()
        finally:
            rows.append(row)
    return window(rows[initial:])


def training_day(now, root=LOCAL):
    from zoneinfo import ZoneInfo
    day = now.astimezone(ZoneInfo("America/Denver")).date().isoformat()
    if json.loads((root/"recording-days.json").read_text()).get(day)!="train":
        raise StopTrial("Training day required for geometry")
    return day


def trial(seconds, report, hz=None, track=False, geometry=False, visual_guard=False, near_freeze=False):
    available()
    if geometry:
        if not track or not hz:
            raise StopTrial("Geometry requires tracking")
        report["training_day"] = training_day(datetime.now(UTC))
    if defer_reason(max_wait=30, quiet_seconds=3, margin=2):
        raise StopTrial("Thermal deferral")
    feed = Feed()
    rows = report["samples"]
    with connection() as ws:
        before = phase(ws, rows, "baseline", seconds)
        available()
        consumer = None
        if hz:
            from shadow_detection import Consumer
            consumer = Consumer(feed, LOCAL / "models/mdv6.onnx", hz, track=track, geometry=geometry,
                                visual_guard=visual_guard, near_freeze=near_freeze)
            consumer.checked = time.monotonic()
            detector_thread = threading.Thread(target=consumer.run, daemon=True)
            detector_thread.start()
            try:
                phase(ws, rows, "model load", 20, consumer=consumer)
                if not consumer.ready.is_set():
                    raise StopTrial("Model warmup timeout")
            except BaseException:
                feed.stop.set()
                detector_thread.join(timeout=5)
                report["detector"] = consumer.summary()
                raise
        worker = threading.Thread(target=feed.run, daemon=True)
        worker.start()
        try:
            phase(ws, rows, "warmup", 8, feed, consumer)
            after = phase(ws, rows, "reader", seconds, feed, consumer)
            if feed.error or not feed.hardware:
                raise CameraLoss(feed.error or "Hardware decode unavailable")
        except CameraLoss as error:
            report["camera_failure"] = str(error)
            raise
        finally:
            feed.stop.set()
            if consumer:
                detector_thread.join(timeout=5)
                report.update(detector=consumer.summary(), detections=consumer.records)
            worker.join(timeout=6)
            report["reader_stopped"] = not worker.is_alive() and not (consumer and detector_thread.is_alive())
            report.update(decoded=feed.count, hardware=feed.hardware, unstamped=feed.unstamped,
                          max_extra_delay_ms=round(feed.max_drift*1000, 1))
            feed.latest.clear()
        if worker.is_alive() or (consumer and detector_thread.is_alive()):
            raise StopTrial("Reader shutdown timeout")
        if geometry and training_day(datetime.now(UTC))!=report["training_day"]:
            raise StopTrial("Training day changed")
        phase(ws, rows, "recovery", 6)
        report["comparison"] = compare(before, after)
        if consumer and (consumer.error or not consumer.records or not consumer.trace):
            raise StopTrial(consumer.error or "No verified inference")
        measured = [r for r in rows if r["phase"] == "reader"]
        report["reader_fps"] = round((measured[-1]["decoded"]-measured[0]["decoded"])/after["duration_s"], 2)
        if report["reader_fps"] < 29:
            raise StopTrial("Insufficient decode rate")


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, choices=(30, 60, 120), default=30)
    parser.add_argument("--detect-hz", type=int, choices=(1, 2, 5), help="Private CUDA inference trial")
    parser.add_argument("--near-freeze", action="store_true", help="Suppress low-motion samples in the visual guard")
    parser.add_argument("--visual-guard", action="store_true", help="Clear private tracks on repeated or broadly changed samples")
    parser.add_argument("--track", action="store_true", help="Measure anonymous motion associations")
    parser.add_argument("--training-geometry", action="store_true",
                        help="Include bounded private proposal boxes on training days only")
    parser.add_argument("--retries", type=int, choices=(0,1,2), default=0,
                        help="New paired trials after a transient camera loss")
    args = parser.parse_args()
    if args.near_freeze and not args.visual_guard:
        parser.error("--near-freeze requires --visual-guard")
    if args.visual_guard and not args.track:
        parser.error("--visual-guard requires --track")
    if args.training_geometry and not args.track:
        parser.error("--training-geometry requires --track")
    if args.track and not args.detect_hz:
        parser.error("--track requires --detect-hz")
    group = datetime.now(UTC).isoformat()
    with (LOCAL / "reader.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Reader or fit already active") from None
        try:
            report = attempts(lambda index: measure(args, group, index), args.retries,
                              heartbeat=lambda: publish(phase="reconnect wait"))
        except StopTrial as reason:
            raise SystemExit(str(reason)) from None
        finally:
            publish()
    if report["status"] != "measured":
        raise SystemExit(1)


def measure(args, group, index):
    from instar import save
    stamp = datetime.now(UTC)
    path = LOCAL / stamp.strftime("reader-%Y%m%dT%H%M%S%fZ.json")
    report = {"started": stamp.isoformat(), "seconds": args.seconds, "samples": [], "status": "interrupted",
              "group": group, "attempt": index, "epoch": stamp.isoformat()}
    print(path, flush=True)
    try:
        trial(args.seconds, report, args.detect_hz, args.track, args.training_geometry, args.visual_guard, args.near_freeze)
        report["status"] = "measured"
    except StopTrial as reason:
        report["status"] = str(reason)
    except Exception as reason:
        report["status"] = type(reason).__name__
    finally:
        if args.training_geometry and report["status"]!="measured":
            for record in report.get("detections",[]):
                record.pop("geometry",None)
        report["finished"] = datetime.now(UTC).isoformat()
        save(path, json.dumps(report).encode())
        print({k: v for k,v in report.items() if k not in ("samples", "detections")})
    return report


if __name__ == "__main__":
    main()
