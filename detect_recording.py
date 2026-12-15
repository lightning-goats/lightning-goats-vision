"""Sample an approved local recording without connecting to a camera or OBS."""

import argparse
from datetime import datetime, timedelta
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from crop_queue import DEFAULT_QUOTA, DEFAULT_RESERVE, MAX_CONTEXT, MAX_IMAGE
from dashboard import ROOT, Store, utc_now
from detection import Detector
from regions import iou, padded_box, thumbnail
from tracking import Tracker, Detection, appearance


def read_frame(path, offset):
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-protocol_whitelist", "file",
        "-ss", str(offset), "-i", str(path), "-an", "-sn", "-dn", "-filter_threads", "1",
        "-frames:v", "1", "-threads", "1", "-c:v", "png", "-f", "image2pipe", "-",
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, timeout=15, check=True)
    if not result.stdout:
        raise ValueError(f"No video frame at {offset} seconds")
    with Image.open(BytesIO(result.stdout), formats=["PNG"]) as frame:
        return frame.convert("RGB")


class TrackSampler:
    """Match adjacent proposals one-to-one for review grouping only."""

    def __init__(self, method="greedy"):
        self.tracker = None if method == "greedy" else Tracker(method)
        self.tick = 0
        self.blocked = set()
        self.segments = {}
        self.previous = {}
        self.next_id = 1
        self.last_kept = {}

    def associate(self, proposals, image=None):
        if self.tracker is not None:
            observations = [Detection(p.box, appearance(image, p.box)
                                      if self.tracker.method == "appearance" else ()) for p in proposals]
            matches = self.tracker.step("recording", self.tick, observations)
            self.tick += 1
            # Keep the review segments stricter than motion tracks. A gap or
            # obstruction always ends a run of candidates for bulk labelling.
            next_segments = {}
            assignments = []
            self.blocked.clear()
            for match in matches:
                segment = self.segments.get(match.track) if not match.obstructed else None
                if segment is None:
                    segment = self.next_id
                    self.next_id += 1
                if match.obstructed:
                    self.blocked.add(segment)
                else:
                    next_segments[match.track] = segment
                assignments.append(segment)
            self.segments = next_segments
            self.last_kept = {k:v for k,v in self.last_kept.items() if k in assignments}
            return assignments
        pairs = sorted(((iou(box, proposal.box), track, index)
                        for track, box in self.previous.items()
                        for index, proposal in enumerate(proposals)), reverse=True)
        assignments = {}
        used = set()
        for overlap, track, index in pairs:
            if overlap < 0.4:
                break
            if track not in used and index not in assignments:
                assignments[index] = track
                used.add(track)
        for index in range(len(proposals)):
            if index not in assignments:
                assignments[index] = self.next_id
                self.next_id += 1
        self.previous = {assignments[i]: p.box for i, p in enumerate(proposals)}
        self.last_kept = {k: v for k, v in self.last_kept.items() if k in self.previous}
        return [assignments[i] for i in range(len(proposals))]

    def duplicate(self, track, image):
        sample = np.asarray(image.resize((24, 24), Image.Resampling.BILINEAR), dtype=np.int16)
        previous = self.last_kept.get(track)
        if previous is not None and np.abs(sample - previous).mean() <= 8:
            return True
        self.last_kept[track] = sample
        return False


def analyze(args, config, store):
    detector = Detector(args.model, backend=args.backend)
    with args.recording.open("rb") as handle:
        session = file_digest(handle, "sha256").hexdigest()
    started = utc_now()
    sampler = TrackSampler(args.tracker)
    series = sha256(json.dumps([detector.checksum, detector.backend, args.start, args.step, args.threshold,
                                args.tiled, args.tracker]).encode()).hexdigest()
    frames = []
    for index in range(args.count):
        offset = round(args.start + index * args.step, 6)
        frame = read_frame(args.recording, offset)
        before = time.monotonic()
        proposals = detector.detect(frame, args.threshold, args.tiled)
        elapsed = round(1000 * (time.monotonic() - before), 2)
        tracks = sampler.associate(proposals, frame)
        records = []
        for track, proposal in zip(tracks, proposals):
            crop_box = padded_box(proposal.box, frame.size, 0.06)
            crop = frame.crop(crop_box)
            duplicate = sampler.duplicate(track, crop)
            record = {"box": proposal.box, "score": round(proposal.score, 5),
                      "obstructed": track in sampler.blocked,
                      "track": track, "near_duplicate": duplicate}
            records.append(record)
            if not args.collect or duplicate:
                continue
            instant = args.recorded_utc + timedelta(seconds=offset)
            provenance = {
                "source": "approved-recording", "session": session, "track": str(track), "series": series,
                "tracker": args.tracker, "obstructed": track in sampler.blocked,
                "captured_utc": instant.isoformat(), "offset_s": offset,
                "timestamp_basis": args.timestamp_basis,
                "frame_size": frame.size, "box": proposal.box, "crop_box": crop_box,
                "detector": detector.checksum, "backend": detector.backend, "category": detector.category,
                "score": record["score"],
            }
            context = frame.crop(padded_box(proposal.box, frame.size, 0.7))
            crop_id, inserted = store.crops.add(
                thumbnail(crop, 448, MAX_IMAGE), provenance,
                config.get("crop_quota_bytes", DEFAULT_QUOTA),
                config.get("reserve_bytes", DEFAULT_RESERVE),
                context=thumbnail(context, 800, MAX_CONTEXT))
            record.update(crop_id=crop_id, inserted=inserted)
        frames.append({"offset_s": offset, "size": frame.size, "proposals": records,
                       "inference_ms": elapsed})
    return {"started": started, "ended": utc_now(), "session": session,
            "provider_trace": detector.trace,
            "detector": detector.checksum, "backend": detector.backend, "category": detector.category,
            "class_id": detector.class_id, "input_size": 640, "threshold": args.threshold,
            "tiled": args.tiled, "collected": args.collect, "tracker": args.tracker,
            "code_sha256": sha256(Path(__file__).read_bytes() + (ROOT / "detection.py").read_bytes()).hexdigest(),
            "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--tracker", choices=("greedy", "overlap", "motion", "appearance"), default="motion")
    parser.add_argument("--config", type=Path, default=ROOT / "config.example.json")
    parser.add_argument("--start", type=float, default=0.5)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--step", type=float, default=1)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--recorded-utc", type=datetime.fromisoformat)
    parser.add_argument("--timestamp-basis", choices=("verified", "estimated"), default="estimated")
    args = parser.parse_args()
    if not args.recording.is_file() or args.recording.suffix.lower() not in (".mp4", ".mkv", ".mov"):
        parser.error("Choose a local MKV, MP4 or MOV")
    if args.collect and (not args.recorded_utc or args.recorded_utc.utcoffset() != timedelta(0)):
        parser.error("Collection needs --recorded-utc with a UTC offset")
    if not (0 <= args.start < 86400 and 0.2 <= args.step <= 3600 and 1 <= args.count <= 1000
            and 0.01 <= args.threshold <= 1):
        parser.error("Invalid sample times, count or threshold")
    config = json.loads(args.config.read_text())
    store = Store(ROOT / config["database"]) if args.collect else None
    result = analyze(args, config, store)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
