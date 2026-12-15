"""Turn previously collected JPEGs into independent, unlabelled review proposals."""

import argparse
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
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

STATUS = ROOT / "local" / "inference-status.json"


def status(state, **measurements):
    record = {"state": state, "updated": utc_now(), "backend": "cuda", **measurements}
    save(STATUS, json.dumps(record).encode())
    print(json.dumps(record), flush=True)


def process(store, path, detector, threshold):
    match = SNAPSHOT.fullmatch(path.name)
    if not match or path.is_symlink():
        raise ValueError("Expected a collector-owned JPEG")
    stamp, channel, checksum = match.groups()
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError("Snapshot no longer matches its capture digest")
    received = datetime.strptime(stamp, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=UTC)
    with Image.open(BytesIO(raw), formats=["JPEG"]) as source:
        image = source.convert("RGB")
    before = time.monotonic()
    proposals = detector.detect(image, threshold=threshold, tiled=True)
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
              "provider_trace": detector.trace}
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
    for path in sorted(folder.glob(f"instar-*-{channel}-*.jpg")):
        match = SNAPSHOT.fullmatch(path.name)
        if match and match[3] not in completed and not path.is_symlink():
            result.append(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--model", type=Path, default=ROOT / "local/models/mdv6.onnx")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--idle-only", action="store_true",
                        help="Defer unattended inference while OBS is running")
    args = parser.parse_args()
    if not 1 <= args.limit <= 12:
        parser.error("Process one to twelve images at a time")
    if args.idle_only and args.backend != "cuda":
        parser.error("Automatic import requires the GPU")
    if not collection_allowed():
        if args.idle_only:
            status("disabled")
        return
    if args.idle_only and obs_running():
        status("waiting for OBS to close")
        return
    config = json.loads(args.config.read_text())
    store = Store(ROOT / config["database"], config)
    channel = json.loads(SETTINGS.read_text())["channel"]
    paths = pending(store, FOLDER, channel)
    if not paths:
        if args.idle_only:
            status("queue empty")
        return
    detector = None
    for path in paths[:args.limit]:
        if args.idle_only:
            cause = defer_reason()
            if cause or obs_running():
                status("waiting for thermal headroom" if cause else "waiting for OBS to close")
                break
            try:
                check_headroom(telemetry())
            except (RuntimeError, OSError):
                status("waiting for GPU headroom")
                break
        if not path.is_file():
            continue
        if detector is None:
            from detection import Detector
            detector = Detector(args.model, backend=args.backend)
        if not collection_allowed() or (args.idle_only and obs_running()):
            if args.idle_only:
                status("paused")
            break
        report = process(store, path, detector, threshold=0.40)
        print(json.dumps(report), flush=True)
        if args.idle_only:
            status("processed", inference_ms=report["inference_ms"], inserted=report["inserted"],
                   cuda_convolutions=detector.trace["convolutions"]["CUDAExecutionProvider"])


if __name__ == "__main__":
    import sys

    try:
        main()
    except Exception:
        if "--idle-only" in sys.argv:
            status("import failed")
        raise
