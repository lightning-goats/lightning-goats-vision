"""Turn previously collected JPEGs into independent, unlabelled review proposals."""

import argparse
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
import subprocess
from pathlib import Path
import time

from PIL import Image

from crop_queue import DEFAULT_QUOTA, DEFAULT_RESERVE, MAX_CONTEXT, MAX_IMAGE
from dashboard import ROOT, Store, utc_now
from instar import FOLDER, SETTINGS, SNAPSHOT, save
from pascal_probe import telemetry, check_headroom
from host_pressure import defer_reason, obs_running
from regions import padded_box, thumbnail
from vision_control import collection_allowed
from shadow_runtime import pause_optional
from snapshot_archive import cutoff, describe

STATUS = ROOT / "local" / "inference-status.json"


def status(state, **measurements):
    record = {"state": state, "updated": utc_now(), "backend": "cuda", **measurements}
    save(STATUS, json.dumps(record).encode())
    print(json.dumps(record), flush=True)


def process(store, path, detector, threshold):
    match = SNAPSHOT.fullmatch(path.name)
    if not match or not describe(path, cutoff(store.path.parent)):
        raise ValueError("Expected a collector-owned JPEG")
    stamp, channel, checksum = match.groups()
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError("Snapshot no longer matches its capture digest")
    received = datetime.strptime(stamp, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=UTC)
    calendar = store.path.parent / "recording-days.json"
    view_log = None
    if calendar.is_file():
        from reviewed_dataset import ensure_roles, freeze_receipt
        from zoneinfo import ZoneInfo
        days = json.loads(calendar.read_text())
        with store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            ensure_roles(db)
            zone = ZoneInfo("America/Denver")
            freeze_receipt(db, days, zone, checksum, received.isoformat())
            if days.get(received.astimezone(zone).date().isoformat()) == "train":
                view_log = []
    with Image.open(BytesIO(raw), formats=["JPEG"]) as source:
        image = source.convert("RGB")
    before = time.monotonic()
    # Greedy suppression visits high scores first, so lower scores cannot
    # suppress a review proposal. Keep a bounded comparison without another pass.
    floor = min(.30, threshold)
    candidates = detector.detect(image, threshold=floor, tiled=True, view_log=view_log)
    proposals = [p for p in candidates if p.score >= threshold]
    comparison = [p for p in candidates if p.score < threshold]
    elapsed = round((time.monotonic() - before) * 1000)
    inserted = 0
    for index, proposal in enumerate(proposals, 1):
        crop_box = padded_box(proposal.box, image.size, 0.08)
        surroundings = padded_box(proposal.box, image.size, 0.6)
        meta = {
            "source": "approved-recording", "origin": "instar-snapshot", "channel": int(channel),
            "captured_utc": received.isoformat(), "timestamp_basis": "received", "queued_utc": utc_now(),
            "session": checksum, "track": str(index), "frame_size": image.size,
            "category": detector.category, "score": round(proposal.score, 5),
            "box": proposal.box, "crop_box": crop_box, "context_box": surroundings,
            "detector": detector.checksum, "backend": detector.backend,
        }
        crop = thumbnail(image.crop(crop_box), 320, MAX_IMAGE)
        context = thumbnail(image.crop(surroundings), 448, MAX_CONTEXT)
        _, added = store.crops.add(
            crop, meta, store.config.get("crop_quota_bytes", DEFAULT_QUOTA),
            store.config.get("reserve_bytes", DEFAULT_RESERVE), context=context)
        inserted += int(added)
    report = {"channel": int(channel), "received": received.isoformat(), "processed": utc_now(),
              "proposals": len(proposals), "inserted": inserted, "detector": detector.checksum,
              "threshold": threshold, "backend": detector.backend, "inference_ms": elapsed,
              "forward_ms": detector.forward_ms,
              "detections": [{"box": p.box, "score": round(p.score, 5)} for p in proposals],
              "provider_trace": detector.trace}
    if view_log is not None:
        report["views"] = view_log
    if floor < threshold:
        report["comparison"] = {
            "threshold": floor, "truncated": len(comparison) > 8,
            "extra": [{"box": p.box, "score": round(p.score, 5)} for p in comparison[:8]],
        }
    with store.connect() as db:
        db.execute("INSERT OR IGNORE INTO snapshot_runs VALUES (?, ?)", (checksum, json.dumps(report)))
    return report


def pending(store, folder, channel):
    with store.connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS snapshot_runs (
            checksum TEXT PRIMARY KEY, report TEXT NOT NULL
        )""")
        completed = {row[0] for row in db.execute("SELECT checksum FROM snapshot_runs")}
    result = []
    oldest = cutoff(store.path.parent)
    for path in sorted(folder.glob(f"instar-*-{channel}-*.jpg")):
        match = SNAPSHOT.fullmatch(path.name)
        if match and match[3] not in completed and describe(path, oldest):
            result.append(path)
    return result


class Deferred(Exception):
    pass


class SnapshotGuard:
    """Require a quiet interval and fresh GPU readings before each pass."""

    def __init__(self):
        self.initial = None
        self.minimum_free = None

    def __call__(self):
        if not collection_allowed():
            raise Deferred("disabled")
        if pause_optional():
            raise Deferred("paused")
        if self.initial is None:
            reason = defer_reason(max_wait=30, quiet_seconds=3, margin=2)
        else:
            reason = defer_reason(max_wait=12, quiet_seconds=1, margin=2)
        if reason:
            raise Deferred("waiting for thermal headroom")
        try:
            gpu = telemetry()
            if self.initial is None:
                check_headroom(gpu)
                self.initial = gpu
                self.minimum_free = gpu["free_mib"]
            self.minimum_free = min(self.minimum_free, gpu["free_mib"])
            if (gpu["free_mib"] < 1024 or self.initial["free_mib"]-gpu["free_mib"] > 2048
                    or gpu["gpu_c"] >= 80 or gpu["busy_pct"] >= 40 or gpu["encoder_pct"] >= 50):
                raise Deferred("waiting for GPU headroom")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            raise Deferred("waiting for GPU headroom") from error
        if not collection_allowed():
            raise Deferred("disabled")


def recent_success(path, now):
    try:
        record = json.loads(path.read_text())
        age = (now - datetime.fromisoformat(record["updated"])).total_seconds()
        return record.get("state") == "processed" and 0 <= age < 600
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--model", type=Path, default=ROOT / "local/models/mdv6.onnx")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--scheduled", action="store_true", help="Publish automatic importer status")
    parser.add_argument("--idle-only", action="store_true", help="Additionally require OBS to be closed")
    args = parser.parse_args()
    if not 1 <= args.limit <= 12:
        parser.error("Process one to twelve images at a time")
    automatic = args.scheduled or args.idle_only
    if args.backend != "cuda" and (automatic or obs_running()):
        parser.error("Automatic import and OBS sessions require CUDA")
    if not collection_allowed():
        raise Deferred("disabled")
    if pause_optional():
        raise Deferred("paused")
    if args.idle_only and obs_running():
        raise Deferred("waiting for OBS to close")
    if args.scheduled and obs_running() and recent_success(STATUS, datetime.now(UTC)):
        print("Skipping early timer after recent GPU import")
        return
    config = json.loads(args.config.read_text())
    store = Store(ROOT / config["database"], config)
    channel = json.loads(SETTINGS.read_text())["channel"]
    paths = pending(store, FOLDER, channel)
    if not paths:
        if automatic:
            status("queue empty")
        return
    guard = SnapshotGuard() if args.backend == "cuda" else None
    detector = None
    for index, path in enumerate(reversed(paths)):
        if index >= args.limit or (index and obs_running()):
            break
        if not path.is_file():
            continue
        if detector is None:
            from detection import Detector
            detector = Detector(args.model, backend=args.backend, snapshot_guard=guard)
        if not collection_allowed() or (args.idle_only and obs_running()):
            raise Deferred("paused")
        report = process(store, path, detector, threshold=0.40)
        print(json.dumps({k:v for k,v in report.items() if k!="views"}), flush=True)
        if automatic:
            status("processed", inference_ms=report["inference_ms"], inserted=report["inserted"],
                   proposals=report["proposals"], forward_ms=round(sum(report["forward_ms"])),
                   cuda_convolutions=detector.trace["convolutions"]["CUDAExecutionProvider"],
                   sampled_vram_mib=guard.initial["free_mib"]-guard.minimum_free)
        if obs_running():
            break


if __name__ == "__main__":
    import sys

    automatic = "--scheduled" in sys.argv or "--idle-only" in sys.argv
    try:
        main()
    except Deferred as error:
        if automatic:
            status(str(error))
        else:
            raise SystemExit(str(error))
    except Exception:
        if automatic:
            status("import failed")
        raise
