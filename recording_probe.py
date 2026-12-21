"""Guarded comparison of anonymous tracks on a short, annotated training recording."""

import argparse
from contextlib import closing
from datetime import UTC, datetime
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3
import time

from clip_timing import aligned
from detector_sweep import check_sample, LOCAL, ROOT
from profile_trial import available
from tracking import appearance
from vision_control import OverlayGate

HZ = 5


LEFT=(0,80,640,720)


def edge_boxes(detector,image):
    from dataclasses import replace
    if image.size!=(1280,720):
        raise ValueError("Expected a 720p indexed recording")
    accepted=[]
    rejected=0
    for proposal in detector.detect(image.crop(LEFT),threshold=.2):
        x,y,r,b=proposal.box
        # The top and right sides are artificial cuts. Left and bottom are real.
        if y<=2 or r>=638 or x<0 or b>640 or x>=r or y>=b:
            rejected+=1
            continue
        accepted.append(replace(proposal,box=(x,y+80,r,b+80)))
    return accepted,rejected


def capture(path, anchors, db, report, *, left=False):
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
    if left and (anchors is not None or not managed):
        raise ValueError("Edge trial needs an indexed managed recording")
    sample_times=None
    if anchors is None:
        row=db.execute("SELECT manifest FROM clip_index WHERE session=?",(session,)).fetchone()
        if not row:
            raise ValueError("Prepare training clip first")
        index=json.loads(row[0])
        from clip_review import permitted
        if not permitted(db,LOCAL,session,index):
            raise ValueError("Training clip required")
        sample_times=[f["ms"] for f in index["frames"]]
        anchors=dict(source=session,boxes=[None]*len(index["frames"]))
    if not 1 <= len(anchors["boxes"]) <= 30:
        raise ValueError("Select at most six seconds")
    check_sample(db, session, anchors)
    from fit_guard import healthy,timer_gap
    from broadcast_window import public_stats
    from host_pressure import obs_running
    if not timer_gap(lead_seconds=80):
        raise RuntimeError("Insufficient camera timer gap")
    streaming=obs_running()
    gate = OverlayGate()
    guard = SnapshotGuard()
    def check():
        available()
        guard()
        available()
        if not gate.allows_output():
            raise RuntimeError("Control changed")
        if (streaming or obs_running()) and not healthy(public_stats(LOCAL/"obs-counters.json")):
            raise RuntimeError("OBS health unavailable or degraded")

    detector = Detector(LOCAL/"models/mdv6.onnx", snapshot_guard=check)
    report.update(source=session, detector=detector.checksum, frames=[], hz=HZ, threshold=.4, proposal_floor=.2)
    if left:
        report["region"]=LEFT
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
            if frame.time is None or round(frame.time*1000)<99+200*index:
                continue
            if not aligned(index,round(frame.time*1000)):
                raise ValueError("Missing sample")
            if sample_times and round(frame.time*1000)!=sample_times[index]:
                raise ValueError("Recording index timestamp mismatch")
            image = frame.to_image()
            if left:
                boxes,rejected=edge_boxes(detector,image)
            else:
                boxes,rejected=detector.detect(image,threshold=.2),0
            if not gate.allows_output():
                raise RuntimeError("Control changed")
            report.update(trace=detector.trace)
            report["frames"].append({"timestamp":frame.time, "boundary_rejects":rejected, "forward_ms":detector.forward_ms[0],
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
    parser.add_argument("--left",action="store_true",help="Experimental left crop only")
    args = parser.parse_args()
    stamp = datetime.now(UTC)
    path = LOCAL / stamp.strftime("motion-%Y%m%dT%H%M%S%fZ.json")
    print(path,flush=True)
    report = {"started":stamp.isoformat(), "status":"interrupted"}
    database = ROOT / json.loads((ROOT/"config.json").read_text())["database"]
    try:
        with closing(sqlite3.connect(database.as_uri()+"?mode=ro", uri=True)) as db:
            from fit_guard import reserve_reader
            with reserve_reader(LOCAL) as acquired:
                if not acquired:
                    raise RuntimeError("Reader busy")
                capture(args.recording,json.loads(args.annotations.read_text()) if args.annotations else None,db,report,left=args.left)
        report["status"] = "measured"
    except Exception as exc:
        report["status"] = type(exc).__name__
        raise
    finally:
        report["finished"] = datetime.now(UTC).isoformat()
        save(path,json.dumps(report).encode())


if __name__ == "__main__":
    main()
