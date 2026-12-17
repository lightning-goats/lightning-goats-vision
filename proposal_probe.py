"""Compare Open Images classes or MegaDetector score bands. Private training stills only."""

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

from detection import Detector, MEGADETECTOR, OPEN_IMAGES, Proposal, suppress, source_box
from detector_sweep import LOCAL, ROOT, check_sample
from scene_audit import scores
from regions import PEN, WIDE_PEN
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


def score_bands(targets, proposals):
    """Keep existing strong assignments fixed when assessing additional detections."""
    from detector_audit import match
    from regions import iou

    strong = [p for p in proposals if p["score"] >= .40]
    weak = [p for p in proposals if .20 <= p["score"] < .40]
    found = match(targets, strong)
    missing = [t for i,t in enumerate(targets) if i not in found]
    added = match(missing, weak)
    unused = [p for i,p in enumerate(weak) if i not in added.values()]
    duplicates = sum(any(iou(p["box"],t) >= .5 for t in targets) for p in unused)
    return {"strong": scores(targets, strong), "combined": scores(targets, strong+weak),
            "additional_hits": len(added), "duplicates": duplicates,
            "unmatched_weak": len(unused)-duplicates}


def animal_frame(detector, image, targets, region):
    """Score in original coordinates including all goats outside the selected view."""
    x,y,r,b = region
    if not 0 <= x < r <= image.width or not 0 <= y < b <= image.height:
        raise ValueError("Invalid view")
    predictions = []
    for p in detector.detect(image.crop(region), threshold=.20):
        left,top,right,bottom = p.box
        predictions.append({"box":(left+x,top+y,right+x,bottom+y), "score":p.score})
    contained = sum(x <= a and y <= c and d <= r and e <= b for a,c,d,e in targets)
    return {"region":region, "contained":contained, "predictions":predictions,
            "forward_ms":detector.forward_ms, **score_bands(targets, predictions)}


def run(db, records, *, bands=False, pen=False, wide_pen=False):
    from profile_trial import available
    if pen and wide_pen:
        raise ValueError("Choose one pen region")
    bands = bands or pen or wide_pen
    guard = SnapshotGuard()
    def check():
        available()
        guard()
        available()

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
                name = "mdv6.onnx" if bands else "yolov8n-oiv7.onnx"
                detector = Detector(LOCAL/"models"/name, snapshot_guard=check)
                if bands and detector.checksum != MEGADETECTOR:
                    raise ValueError("Expected the pinned MegaDetector model")
            if bands:
                region = WIDE_PEN if wide_pen else PEN if pen else (0,0,*image.size)
                frames.append({"source":session, **animal_frame(detector, image.convert("RGB"),
                                                                record["targets"], region)})
                continue
            proposals = candidates(detector, image.convert("RGB"))
        frames.append({"source": session, "forward_ms": detector.forward_ms,
                       "predictions": [{"box": p.box, "scores": [p.score, p.label, p.goat]} for p in proposals],
                       **compare(record["targets"], proposals)})
    return {"timestamp": datetime.now(UTC).isoformat(), "detector": detector.checksum,
            "trace": detector.trace, "classes": ("Animal",) if bands else LABELS, "frames": frames}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--bands", action="store_true", help="Compare full-view MegaDetector 0.20 and 0.40")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pen", action="store_true", help="Run paired thresholds on a fixed enlarged pen view")
    group.add_argument("--wide-pen", action="store_true", help="Use the wider training-derived pen view")
    args = parser.parse_args()
    db_path = ROOT / json.loads(args.config.read_text())["database"]
    with closing(sqlite3.connect(db_path.as_uri()+"?mode=ro", uri=True)) as db:
        print(json.dumps(run(db, json.loads(args.annotations.read_text()), bands=args.bands,
                             pen=args.pen, wide_pen=args.wide_pen)))
