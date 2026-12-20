"""Guarded comparison of anonymous tracks on a short, annotated training recording."""

import argparse
from contextlib import closing
from datetime import UTC, datetime
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3
import time

from detector_sweep import check_sample, LOCAL, ROOT
from profile_trial import available
from tracking import appearance
from vision_control import OverlayGate

HZ = 5


def capture(path, anchors, db, report):
    import av
    from av.codec.hwaccel import HWAccel
    from detection import Detector
    from snapshot_review import SnapshotGuard

    from clip_store import PATTERN,LIMIT
    recordings=(LOCAL/"recordings").resolve()
    managed=path.parent.resolve()==recordings/"sequences"
    if path.suffix!=".mkv" or (not managed and path.parent.resolve()!=recordings):
        raise ValueError("Expected an approved local MKV")
    if managed and (path.is_symlink() or not PATTERN.fullmatch(path.name) or path.stat().st_size>LIMIT):
        raise ValueError("Invalid managed clip")

    with path.open("rb") as f:
        session = file_digest(f, "sha256").hexdigest()
    if managed and path.stem[-64:]!=session:
        raise ValueError("Changed clip")
    if anchors is None:
        row=db.execute("SELECT manifest FROM clip_index WHERE session=?",(session,)).fetchone()
        if not row:
            raise ValueError("Prepare training clip first")
        index=json.loads(row[0])
        from clip_review import permitted
        if not permitted(db,LOCAL,session,index):
            raise ValueError("Training clip required")
        anchors=dict(source=session,boxes=[None]*len(index["frames"]))
    if not 1 <= len(anchors["boxes"]) <= 30:
        raise ValueError("Select at most six seconds")
    check_sample(db, session, anchors)
    gate = OverlayGate()
    guard = SnapshotGuard()
    def check():
        available()
        guard()
        available()
        if not gate.allows_output():
            raise RuntimeError("Control changed")

    detector = Detector(LOCAL/"models/mdv6.onnx", snapshot_guard=check)
    report.update(source=session, detector=detector.checksum, frames=[], hz=HZ, threshold=.4, proposal_floor=.2)
    start = time.monotonic()
    with av.open(str(path), format="matroska", options={"protocol_whitelist":"file"},
                 hwaccel=HWAccel("cuda", allow_software_fallback=False)) as video:
        stream = video.streams.video[0]
        if (stream.width, stream.height) != ((1280,720) if managed else (1920,1080)):
            raise ValueError("Unexpected recording size")
        report["frame_size"]=[stream.width,stream.height]
        stream.codec_context.thread_count = 1
        for frame in video.decode(video=0):
            if not gate.allows_output() or time.monotonic()-start > 130:
                raise RuntimeError("Recording analysis stopped")
            if not stream.codec_context.is_hwaccel:
                raise RuntimeError("No hardware decode")
            index = len(report["frames"])
            target = (index+.5)/HZ
            if frame.time is None or frame.time < target-.001:
                continue
            if frame.time > target+.04:
                raise ValueError("Missing sample")
            image = frame.to_image()
            boxes = detector.detect(image, threshold=.2)
            if not gate.allows_output():
                raise RuntimeError("Control changed")
            report.update(trace=detector.trace)
            report["frames"].append({"timestamp":frame.time, "forward_ms":detector.forward_ms[0],
                "items":[{"box":p.box, "score":p.score, "appearance":appearance(image,p.box)} for p in boxes if p.score >= .4],
                "weak":[{"box":p.box, "score":p.score} for p in boxes if .2 <= p.score < .4]})
            if index+1 == len(anchors["boxes"]):
                return
    raise ValueError("Recording ended early")


def main():
    from instar import save
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("annotations", type=Path,nargs="?",help="Omit to use indexed sample count")
    args = parser.parse_args()
    stamp = datetime.now(UTC)
    path = LOCAL / stamp.strftime("motion-%Y%m%dT%H%M%S%fZ.json")
    print(path,flush=True)
    report = {"started":stamp.isoformat(), "status":"interrupted"}
    database = ROOT / json.loads((ROOT/"config.json").read_text())["database"]
    try:
        with closing(sqlite3.connect(database.as_uri()+"?mode=ro", uri=True)) as db:
            capture(args.recording,json.loads(args.annotations.read_text()) if args.annotations else None,db,report)
        report["status"] = "measured"
    except Exception as exc:
        report["status"] = type(exc).__name__
        raise
    finally:
        report["finished"] = datetime.now(UTC).isoformat()
        save(path,json.dumps(report).encode())


if __name__ == "__main__":
    main()
