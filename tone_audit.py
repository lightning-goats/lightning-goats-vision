"""Check one additional lower view on complete December 15 training scenes."""
from contextlib import closing
from datetime import datetime, UTC
import json
import sqlite3

from dashboard import ROOT
from detector_dataset import latest
from detector_audit import match
from foreground_probe import REGION, source, tone_table
from recognition import digest
from regions import iou
from scene_audit import scores
from snapshot_archive import outside_targets


def cohort(db):
    rows = []
    for key, raw, split in latest(db):
        if split != "train":
            continue
        row = json.loads(raw)
        if (row["state"] != "complete" or not row["received"].startswith("2026-12-15T")
                or not any(t[3] > 450 for t in row["targets"]) or outside_targets(db, row)):
            continue
        report = db.execute("SELECT report FROM snapshot_runs WHERE checksum=?", (key,)).fetchone()
        if report and json.loads(report[0]).get("backend") == "cuda":
            rows.append(dict(row, source=key))
    if not 1 <= len(rows) <= 6:
        raise ValueError("Expected one to six qualifying training scenes")
    return rows


def compare(targets, saved, extras):
    # Give the archived detector priority, even over a stronger new box.
    combined = list(saved)
    for p in sorted(extras, key=lambda p: -p["score"]):
        if p["score"] >= .4 and all(iou(p["box"], q["box"]) < .45 for q in combined):
            combined.append(p)
    before = set(match(targets, saved))
    after = set(match(targets, combined))
    return dict(**scores(targets, combined), gained=sorted(after-before), lost=sorted(before-after),
                lower_hits=sum(targets[i][3] > 450 for i in after))


def run(db):
    from detection import Detector, MEGADETECTOR
    from profile_trial import available
    from snapshot_review import SnapshotGuard
    from raw_proposals import verify
    from fit_guard import healthy, public_stats
    guard = SnapshotGuard()

    def check():
        available()
        guard()
        available()
        if not healthy(public_stats(ROOT/"local/obs-counters.json")):
            raise RuntimeError("OBS health unavailable or degraded")

    records = cohort(db)
    detector = None
    frames = []
    for record in records:
        check()
        image, report = verify(db, record)
        if detector is None:
            detector = Detector(ROOT/"local/models/mdv6.onnx", snapshot_guard=check)
            if detector.checksum != MEGADETECTOR:
                raise ValueError("Unexpected detector")
        saved, targets = report["detections"], record["targets"]
        frame = dict(source=record["source"], baseline=compare(targets, saved, []),
                     lower_count=sum(t[3] > 450 for t in targets))
        crop = image.crop(REGION)
        for name, pixels in (("plain", crop), ("sqrt", crop.point(tone_table("sqrt")))):
            boxes = detector.detect(pixels, threshold=.2)
            proposals = [dict(box=source(p.box, False), score=p.score) for p in boxes]
            frame[name] = dict(**compare(targets, saved, proposals), proposals=proposals,
                               forward_ms=detector.forward_ms)
        frames.append(frame)
    check()
    if records != cohort(db):
        raise ValueError("Scene reviews changed during trial")
    return dict(timestamp=datetime.now(UTC).isoformat(), annotation=digest(records),
                detector=detector.checksum, region=REGION, trace=detector.trace, frames=frames)


if __name__ == "__main__":
    path = ROOT/json.loads((ROOT/"config.json").read_text())["database"]
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        print(json.dumps(run(db)))
