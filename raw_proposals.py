"""Inspect one frozen training receipt before MegaDetector filtering, in memory only."""

import argparse
from contextlib import closing
from datetime import datetime, UTC
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from detection import MEGADETECTOR, Proposal, create_session, prepare, source_box, suppress, views
from detector_audit import match
from detector_sweep import LOCAL, ROOT, check_sample
from gpu_trace import trace_summary
from recognition import digest
from regions import iou
from snapshot_archive import cutoff, describe, MAX_JPEG
from snapshot_review import SnapshotGuard


def instrument(weights):
    import onnx
    if sha256(weights).hexdigest() != MEGADETECTOR:
        raise ValueError("Expected the pinned MegaDetector")
    model = onnx.load_model_from_string(weights)
    for name in ("boxes_clipped", "scores_bnc", "scores_bnc_filtered"):
        model.graph.output.append(onnx.helper.make_tensor_value_info(
            name, onnx.TensorProto.FLOAT, [1, None, 4 if name == "boxes_clipped" else 3]))
    return model.SerializeToString()


def raw_metrics(boxes, scores, filtered, padding, region, targets):
    """Same clipping and pixel rounding as source_box, vectorized over raw anchors."""
    if boxes.shape != (len(scores), 4) or scores.shape != filtered.shape or scores.ndim != 1:
        raise ValueError("Unexpected output dimensions")
    if not all(np.isfinite(arr).all() for arr in (boxes, scores, filtered)):
        raise ValueError("Invalid detector values")
    x,y,r,b = region
    left,top,w,h = padding
    scale = [(r-x)/w, (b-y)/h]*2
    mapped = np.rint((boxes.astype(float)-[left,top]*2)*scale+[x,y]*2)
    a,c,d,e = np.clip(mapped, [x,y]*2, [r,b]*2).T
    area = np.maximum(0,d-a)*np.maximum(0,e-c)
    results = []
    for x1,y1,x2,y2 in targets:
        overlap = np.maximum(0,np.minimum(d,x2)-np.maximum(a,x1))*np.maximum(
            0,np.minimum(e,y2)-np.maximum(c,y1))
        iou = overlap / (area+(x2-x1)*(y2-y1)-overlap)
        eligible = iou >= .5
        results.append(dict(anchors=int(eligible.sum()), best_iou=float(iou.max(initial=0)),
                            raw=float(scores[eligible].max(initial=0)),
                            after_size=float(filtered[eligible].max(initial=0))))
    return results


def verify(db, record, *, allow_empty=False):
    session = record["source"]
    if len(session) != 64 or any(c not in "0123456789abcdef" for c in session):
        raise ValueError("Invalid receipt")
    check_sample(db, session, record)
    path, = (LOCAL/"recordings/instar").glob(f"instar-*-13-{session}.jpg")
    info = describe(path, cutoff(LOCAL))
    if not info or record["received"] != info["received"]:
        raise ValueError("Missing or changed receipt")
    day = datetime.fromisoformat(info["received"]).astimezone(ZoneInfo("America/Denver")).date().isoformat()
    if not db.execute("SELECT 1 FROM dataset_roles WHERE kind='day' AND identifier=? AND split='train'",
                      (day,)).fetchone():
        raise ValueError("Expected training day")
    saved = json.loads(db.execute("SELECT report FROM snapshot_runs WHERE checksum=?",(session,)).fetchone()[0])
    if (saved["received"] != info["received"] or saved["detector"] != MEGADETECTOR or
            saved["threshold"] != .4 or saved["backend"] != "cuda" or saved["channel"] != 13 or
            len(saved["detections"]) != saved["proposals"]):
        raise ValueError("Need matching CUDA baseline")
    targets = record["targets"]
    if (record["frame_size"] != [1280,720] or not (0 if allow_empty else 1) <= len(targets) <= 8 or
            any(not (0 <= x < r <= 1280 and 0 <= y < b <= 720) for x,y,r,b in targets)):
        raise ValueError("Invalid annotations")
    with path.open("rb") as f:
        raw = f.read(MAX_JPEG+1)
    if len(raw) > MAX_JPEG or sha256(raw).hexdigest() != session:
        raise ValueError("Receipt digest mismatch")
    with Image.open(BytesIO(raw),formats=["JPEG"]) as frame:
        if frame.size != (1280,720):
            raise ValueError("Unexpected frame size")
        return frame.convert("RGB"), saved


def run(db, record):
    from profile_trial import available
    guard = SnapshotGuard()

    def check():
        available()
        guard()
        available()

    frame, saved = verify(db, record)
    targets = record["targets"]
    check()
    graph = instrument((LOCAL/"models/mdv6.onnx").read_bytes())
    per_view, proposals = [], []
    with TemporaryDirectory() as folder:
        check()
        session = create_session(graph, "cuda", Path(folder)/"trace")
        for region in views(*frame.size, tiled=True):
            tensor,padding = prepare(frame.crop(region))
            check()
            final,boxes,scores,filtered = session.run(None,{session.get_inputs()[0].name:tensor})
            if not per_view:
                trace = trace_summary(json.loads(Path(session.end_profiling()).read_text()))
            metrics = raw_metrics(boxes[0],scores[0,:,0],filtered[0,:,0],padding,region,targets)
            view_boxes = []
            per_view.append(dict(region=region, targets=metrics, predictions=view_boxes))
            for a,c,d,e,score,label in final[0]:
                if label != 0:
                    continue
                box = source_box((a,c,d,e),padding,region)
                if box[0] < box[2] and box[1] < box[3]:
                    proposals.append(Proposal(box,float(score)))
                    view_boxes.append(dict(box=box,score=float(score)))
    kept = suppress([p for p in proposals if p.score >= .4])
    replay = [dict(box=list(p.box), score=round(p.score,5)) for p in kept]
    if replay != saved["detections"]:
        raise ValueError("Instrumented final detections differ from saved run")
    assigned = match(targets,replay)
    rows = []
    for i,(x,y,r,b) in enumerate(targets):
        peak = {k:max(view["targets"][i][k] for view in per_view)
                for k in ("raw","after_size","best_iou")}
        after_nms = max((p.score for p in proposals if iou(p.box,targets[i]) >= .5),default=0)
        rows.append(dict(index=i, small=(r-x)*(b-y)<9216, matched=i in assigned,
                         after_nms=after_nms, **peak))
    return dict(timestamp=datetime.now(UTC).isoformat(), detector=MEGADETECTOR,
                graph_sha256=sha256(graph).hexdigest(), annotation=digest(record),
                source=record["source"], trace=trace, baseline_confirmed=True, targets=rows, views=per_view)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", help="Unique checksum prefix in local scene drafts")
    parser.add_argument("--annotations",type=Path,default=LOCAL/"scene-drafts.json",
                        help="Optional private list of target boxes for diagnostic subsets")
    args = parser.parse_args()
    drafts = json.loads(args.annotations.read_text())
    record, = (r for r in drafts if r["source"].startswith(args.receipt))
    config = json.loads((ROOT/"config.json").read_text())
    with closing(sqlite3.connect((ROOT/config["database"]).as_uri()+"?mode=ro",uri=True)) as db:
        print(json.dumps(run(db, record)))
