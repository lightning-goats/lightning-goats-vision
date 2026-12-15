"""Check whether Open Images localizes livestock under a broader class. Private training stills only."""

import argparse
import ast
from dataclasses import dataclass
from contextlib import closing
from datetime import datetime, UTC
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import sqlite3

import numpy as np
from PIL import Image

from detection import Detector, OPEN_IMAGES, Proposal, suppress, source_box
from detector_sweep import LOCAL, ROOT, check_sample
from scene_audit import scores
from snapshot_archive import MAX_JPEG, cutoff, describe
from snapshot_review import SnapshotGuard


LABELS = ("Goat", "Animal", "Mammal", "Sheep", "Cattle", "Deer", "Antelope", "Alpaca")
CUTOFFS = (.01, .05, .10, .20, .40)


@dataclass(frozen=True)
class Candidate:
    box: tuple
    score: float
    label: str
    goat: float


def candidates(detector, image):
    if detector.checksum != OPEN_IMAGES:
        raise ValueError("Expected the pinned Open Images detector")
    names = ast.literal_eval(detector.session.get_modelmeta().custom_metadata_map["names"])
    lookup = {name: key for key, name in names.items()}
    region = (0, 0, *image.size)
    detector.forward_ms = []
    prediction, padding = detector._forward(image, region)
    classes = prediction[[4+lookup[name] for name in LABELS]]
    best = classes.argmax(axis=0)
    result = []
    for index in np.flatnonzero(classes.max(axis=0) >= min(CUTOFFS)):
        cx, cy, w, h = prediction[:4, index]
        label = best[index]
        box = source_box((cx-w/2, cy-h/2, cx+w/2, cy+h/2), padding, region)
        if box[2] > box[0] and box[3] > box[1]:
            result.append(Candidate(box, float(classes[label, index]), LABELS[label], float(classes[0, index])))
    return result


def compare(targets, proposals):
    result = {}
    for key, field in (("goat", "goat"), ("pooled", "score")):
        # Suppress independently. A high animal score may have a low goat score.
        boxes = suppress([Proposal(p.box, getattr(p, field)) for p in proposals if getattr(p, field) >= min(CUTOFFS)])
        result[key] = [{"cutoff": t, **scores(targets, [{"box": p.box} for p in boxes if p.score >= t])}
                       for t in CUTOFFS]
    return result


def run(db, records):
    if not 1 <= len(records) <= 5 or len({r["source"] for r in records}) != len(records):
        raise ValueError("Select one to five different receipts")
    detector = None
    frames = []
    for record in records:
        session = record["source"]
        if len(session) != 64 or any(c not in "0123456789abcdef" for c in session):
            raise ValueError("Invalid receipt")
        check_sample(db, session, record)
        path, = (LOCAL / "recordings/instar").glob(f"instar-*-13-{session}.jpg")
        info = describe(path, cutoff(LOCAL))
        if not info:
            raise ValueError("Missing receipt")
        day = datetime.fromisoformat(info["received"]).astimezone(ZoneInfo("America/Denver")).date().isoformat()
        if not db.execute("SELECT 1 FROM dataset_roles WHERE kind='day' AND identifier=? AND split='train'",
                          (day,)).fetchone():
            raise ValueError("Expected training day")
        with path.open("rb") as file:
            raw = file.read(MAX_JPEG+1)
        if len(raw) > MAX_JPEG or sha256(raw).hexdigest() != session:
            raise ValueError("Changed receipt")
        with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
            if image.size != (1280, 720):
                raise ValueError("Expected channel 13 profile")
            if detector is None:
                detector = Detector(LOCAL/"models/yolov8n-oiv7.onnx", snapshot_guard=SnapshotGuard())
            proposals = candidates(detector, image.convert("RGB"))
        frames.append({"source": session, "forward_ms": detector.forward_ms,
                       "predictions": [{"box": p.box, "scores": [p.score, p.label, p.goat]} for p in proposals],
                       **compare(record["targets"], proposals)})
    return {"timestamp": datetime.now(UTC).isoformat(), "detector": detector.checksum,
            "trace": detector.trace, "classes": LABELS, "frames": frames}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args()
    db_path = ROOT / json.loads(args.config.read_text())["database"]
    with closing(sqlite3.connect(db_path.as_uri()+"?mode=ro", uri=True)) as db:
        print(json.dumps(run(db, json.loads(args.annotations.read_text()))))
