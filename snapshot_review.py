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
from instar import FOLDER, SETTINGS, SNAPSHOT
from host_pressure import defer_reason
from regions import padded_box, thumbnail
from vision_control import collection_allowed


def obs_running():
    for path in Path("/proc").glob("[0-9]*/comm"):
        try:
            if path.read_text(errors="replace").strip() == "obs":
                return True
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            continue
    return False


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
            "detector": detector.checksum,
        }
        crop = thumbnail(image.crop(crop_box), 320, MAX_IMAGE)
        context = thumbnail(image.crop(surroundings), 448, MAX_CONTEXT)
        _, added = store.crops.add(
            crop, meta, store.config.get("crop_quota_bytes", DEFAULT_QUOTA),
            store.config.get("reserve_bytes", DEFAULT_RESERVE), context=context)
        inserted += int(added)
    report = {"channel": int(channel), "received": received.isoformat(), "processed": utc_now(),
              "proposals": len(proposals), "inserted": inserted, "detector": detector.checksum,
              "threshold": threshold, "inference_ms": elapsed}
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
    parser.add_argument("--idle-only", action="store_true",
                        help="Defer unattended inference while OBS is running")
    args = parser.parse_args()
    if not 1 <= args.limit <= 12:
        parser.error("Process one to twelve images at a time")
    if not collection_allowed():
        print("Vision disabled")
        return
    if args.idle_only and obs_running():
        print("Deferred while OBS is running")
        return
    config = json.loads(args.config.read_text())
    store = Store(ROOT / config["database"], config)
    channel = json.loads(SETTINGS.read_text())["channel"]
    paths = pending(store, FOLDER, channel)
    if not paths:
        return
    detector = None
    for path in paths[:args.limit]:
        if args.idle_only:
            cause = defer_reason()
            if cause or obs_running():
                print(cause or "Deferred while OBS is running")
                break
        if not path.is_file():
            continue
        if detector is None:
            from detection import Detector
            detector = Detector(args.model)
        if not collection_allowed() or (args.idle_only and obs_running()):
            print("Review import paused")
            break
        print(json.dumps(process(store, path, detector, threshold=0.40)), flush=True)


if __name__ == "__main__":
    main()
