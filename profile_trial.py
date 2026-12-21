"""Bounded video-only probe of one configured camera profile during stable OBS output."""

import argparse
from datetime import datetime, UTC
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import quote
from zoneinfo import ZoneInfo

from broadcast_window import window
from camera_profiles import account, endpoint, PROFILES
from host_pressure import cpu_state, defer_reason
from obs_stats import connection, sample
from vision_control import collection_allowed

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"


class StopTrial(Exception):
    pass


def check(row, previous=None):
    if not row["active"] or row["reconnecting"] or row["fps"] < 29:
        raise StopTrial("OBS output not stable")
    if previous is None:
        return
    if (row["settings_id"] != previous["settings_id"] or row["duration_ms"] < previous["duration_ms"]
            or any(row[key] != previous[key] for key in
                   ("rendering_missed", "encoding_skipped", "network_dropped"))):
        raise StopTrial("OBS counters or scene changed")


def available():
    if not collection_allowed():
        raise StopTrial("Disabled")
    day = datetime.now(ZoneInfo("America/Denver")).date().isoformat()
    check_workers(LOCAL,day)


def check_workers(root,day):
    """Optional probes yield before a dated capture or separate clip preparation."""
    units = ["lightning-goats-snapshots.service","lightning-goats-review-import.service"]
    request = root/("clip-request-"+day)
    clip = "lightning-goats-clip@"+day
    if request.exists():
        units.append(clip+".service")
    states = subprocess.check_output(
        ["systemctl","--user","show","--value","-p","ActiveState",*units],
        text=True,timeout=2).split()
    if states != ["inactive"]*len(units):
        raise StopTrial("Other camera work in progress")
    if len(units)==2 or any((request/name).exists() for name in ("ready","expired")):
        return
    timer = clip+".timer"
    rows = json.loads(subprocess.check_output(
        ["systemctl","--user","list-timers","--all","--output=json",timer],
        text=True,timeout=2))
    for row in rows:
        if (row.get("unit")!=timer or type(row.get("next")) is not int
                or row["next"]<=time.time_ns()//1000+90_000_000):
            raise StopTrial("Dated training window approaching")


def profile_url(config, channel, password_file):
    url = endpoint(config, channel)
    user, password = account(config, password_file)
    return "rtsp://" + quote(user, safe="") + ":" + quote(password, safe="") + "@" + url.removeprefix("rtsp://")


def cadence(times):
    ordered = sorted(set(times))
    if len(ordered) < 6 or ordered[-1] - ordered[0] < 1:
        raise StopTrial("Insufficient packet timestamps")
    return {"unique_pts": len(ordered), "pts_span_s": round(ordered[-1]-ordered[0], 4),
            "observed_fps": round((len(ordered)-1)/(ordered[-1]-ordered[0]), 3)}


def receive(channel, monitor, preview):
    import av
    from instar import SETTINGS, PASSWORD
    config = json.loads(SETTINGS.read_text())
    address = profile_url(config, channel, PASSWORD)
    av.logging.set_level(av.logging.PANIC)
    options = {"rtsp_transport": "tcp", "allowed_media_types": "video", "analyzeduration": "900000",
               "probesize": "2000000", "protocol_whitelist": "rtsp,tcp"}
    times = []
    total = 0
    jpeg = None
    start = time.monotonic()
    with av.open(address, format="rtsp", timeout=(3., 2.), options=options) as source:
        opened = time.monotonic()
        monitor()
        if len(source.streams.video) != 1 or len(source.streams.audio):
            raise StopTrial("Expected one video track only")
        video = source.streams.video[0]
        codec = video.codec_context
        if codec.name != "h264" or not (0 < codec.width <= 2560 and 0 < codec.height <= 1440):
            raise StopTrial("Unexpected video format")
        codec.thread_count = 1
        report = {"codec": codec.name, "width": codec.width, "height": codec.height,
                  "open_ms": round((opened-start)*1000),
                  "reported_fps": float(video.average_rate) if video.average_rate else None}
        last = opened
        for packet in source.demux(video):
            now = time.monotonic()
            if not collection_allowed():
                raise StopTrial("Disabled")
            if now - last >= 1:
                monitor()
                last = now
            total += packet.size
            if total > 8 * 1024**2 or len(times) >= 240 or now - start > 7:
                raise StopTrial("Exceeded reader budget")
            if packet.pts is not None:
                times.append(float(packet.pts * packet.time_base))
            if preview and jpeg is None and packet.is_keyframe:
                for frame in packet.decode():
                    view = frame.to_image(width=640, height=360)
                    buf = BytesIO()
                    view.save(buf, "JPEG", quality=85)
                    jpeg = buf.getvalue()
                    break
            if now - opened >= 3 and len(times) >= 6:
                break
        report.update(cadence(times), packet_bytes=total, preview_decoded=jpeg is not None)
    report["elapsed_ms"] = round(1000*(time.monotonic()-start))
    return report, jpeg


def trial(channel, preview, report):
    available()
    if defer_reason(max_wait=30, quiet_seconds=3, margin=2):
        raise StopTrial("Waiting for stable thermals")
    with connection() as ws:
        rows = report["obs"]
        def observe():
            reading = sample(ws)
            reading["cpu"] = cpu_state()
            rows.append(reading)
            check(reading, rows[0])
            if not reading["cpu"] or reading["cpu"]["cpu_c"] >= reading["cpu"]["critical_c"]:
                raise StopTrial("CPU at thermal limit")
        observe()
        time.sleep(2)
        observe()
        available()
        result, jpeg = receive(channel, observe, preview)
        report.update(result)
        time.sleep(2)
        observe()
        report["counters"] = window(rows)
        return jpeg


def main():
    from instar import save
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", type=int, choices=PROFILES)
    parser.add_argument("--preview", action="store_true", help="Pipe a temporary JPEG thumbnail to a viewer")
    args = parser.parse_args()
    if args.preview and sys.stdout.isatty():
        parser.error("Pipe --preview into a JPEG viewer")
    now = datetime.now(UTC)
    report = {"channel": args.channel, "started": now.isoformat(), "obs": [], "status": "interrupted"}
    target = LOCAL / now.strftime(f"profile-{args.channel}-%Y%m%dT%H%M%SZ.json")
    jpeg = None
    try:
        jpeg = trial(args.channel, args.preview, report)
        report["status"] = "measured"
    except StopTrial as exc:
        report["status"] = str(exc)
    except Exception as exc:
        # Media-library exception strings can contain camera URLs.
        report["status"] = "Unavailable " + type(exc).__name__
    finally:
        report["finished"] = datetime.now(UTC).isoformat()
        save(target, json.dumps(report).encode())
        print(target, {k: v for k, v in report.items() if k not in ("obs", "counters")},
              file=sys.stderr if args.preview else sys.stdout)
    if report["status"] != "measured":
        raise SystemExit(1)
    if jpeg is not None and len(jpeg) <= 256*1024 and collection_allowed():
        sys.stdout.buffer.write(jpeg)


if __name__ == "__main__":
    main()
