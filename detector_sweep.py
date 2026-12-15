"""One guarded GPU pass per tile, several offline cutoffs, no writes to the review queue."""

import argparse
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3

from detector_audit import match
from snapshot_archive import cutoff, describe, MAX_JPEG

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
CUTOFFS = (.05, .10, .20, .30, .40, .50)


def compare(targets, proposals):
    if not 1 <= len(targets) <= 8:
        raise ValueError("Expected one to eight annotated goats")
    rows = []
    for threshold in CUTOFFS:
        selected = [p for p in proposals if p["score"] >= threshold]
        matches = match(targets, selected)
        rows.append({"threshold": threshold, "proposals": len(selected),
                     "hits": len(matches), "unmatched": len(selected) - len(matches),
                     "missed": [i for i in range(len(targets)) if i not in matches]})
    return rows


def check_sample(db, session, annotation):
    if annotation.get("source") != session:
        raise ValueError("Annotation and receipt must identify the same JPEG")
    role = db.execute("SELECT split FROM dataset_roles WHERE kind='session' AND identifier=?",
                      (session,)).fetchone()
    if not role or role[0] != "train":
        raise ValueError("Only previously assigned training images can be swept")


def rear_comparison(image, detector, targets):
    """One full view and one fixed rear-pen region, scored separately and together."""
    from detection import Proposal, suppress

    w, h = image.size
    if (w, h) != (1280, 720):
        raise ValueError("Rear region requires the measured 1280 x 720 profile")
    region = (352, 0, 960, 480)
    full = detector.detect(image, threshold=min(CUTOFFS))
    timings = list(detector.forward_ms)
    x, y = region[:2]
    rear = [Proposal((a+x, b+y, c+x, d+y), p.score)
            for p in detector.detect(image.crop(region), threshold=min(CUTOFFS))
            for a,b,c,d in [p.box]]
    timings.extend(detector.forward_ms)
    result = {}
    for key, boxes in (("full", full), ("rear", rear), ("combined", suppress(full + rear))):
        proposals = [{"box": p.box, "score": p.score} for p in boxes]
        result[key] = {"detections": proposals, "comparison": compare(targets, proposals)}
    return {"views": [(0, 0, w, h), region], "forward_ms": timings, **result}


def run(path, annotation, db, *, tight=False, rear=False):
    from PIL import Image
    from detection import Detector, views
    from snapshot_review import SnapshotGuard

    if path.parent.resolve() != (LOCAL / "recordings/instar").resolve():
        raise ValueError("Expected a retained INSTAR receipt")
    info = describe(path, cutoff(LOCAL))
    if not info:
        raise ValueError("Receipt unavailable or expired")
    check_sample(db, info["session"], annotation)
    with path.open("rb") as file:
        raw = file.read(MAX_JPEG + 1)
    if len(raw) > MAX_JPEG or sha256(raw).hexdigest() != info["session"]:
        raise ValueError("Receipt digest mismatch")
    with Image.open(BytesIO(raw), formats=["JPEG"]) as frame:
        if frame.width * frame.height > 4_000_000:
            raise ValueError("Oversized receipt")
        image = frame.convert("RGB")
    targets = annotation["targets"]
    if not 1 <= len(targets) <= 8:
        raise ValueError("Expected one to eight annotated goats")
    for box in targets:
        if (len(box) != 4 or not all(type(n) is int for n in box)
                or not 0 <= box[0] < box[2] <= image.width or not 0 <= box[1] < box[3] <= image.height):
            raise ValueError("Invalid target box")
    guard = SnapshotGuard()
    detector = Detector(LOCAL / "models/mdv6.onnx", snapshot_guard=guard)
    if rear:
        paired = rear_comparison(image, detector, targets)
        return {"timestamp": datetime.now(UTC).isoformat(), "session": info["session"],
                "detector": detector.checksum, "backend": detector.backend, "targets": targets,
                "annotation_kind": annotation.get("kind", "unspecified"), "iou": .50,
                "trace": detector.trace, **paired}
    proposals = [{"box": p.box, "score": p.score}
                 for p in detector.detect(image, threshold=min(CUTOFFS), tiled=not tight, tight=tight)]
    return {"timestamp": datetime.now(UTC).isoformat(), "session": info["session"],
            "views": views(*image.size, tiled=not tight, tight=tight),
            "detector": detector.checksum, "backend": detector.backend, "targets": targets,
            "annotation_kind": annotation.get("kind", "unspecified"), "iou": .50,
            "trace": detector.trace, "forward_ms": detector.forward_ms,
            "sampled_vram_mib": guard.initial["free_mib"] - guard.minimum_free,
            "detections": proposals, "comparison": compare(targets, proposals)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("annotations", type=Path)
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument("--rear", action="store_true", help="Compare full view and enlarged rear pen")
    layouts.add_argument("--tight", action="store_true", help="Try four smaller central squares after the full view")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args()
    database = ROOT / json.loads(args.config.read_text())["database"]
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        report = run(args.receipt, json.loads(args.annotations.read_text()), db, tight=args.tight, rear=args.rear)
    print(json.dumps(report, indent=2))
