"""One guarded CUDA pass per training receipt on two stacked rear-pen views."""

import argparse
from contextlib import closing
from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3

from detector_audit import match
from recognition import digest
from regions import iou
from scene_audit import scores

ROOT = Path(__file__).resolve().parent
# Both 320 x 160 panels map to a 320 square before the normal 640 input transform.
PANELS = ((384,156,704,316), (576,156,896,316))


def pack(frame):
    from PIL import Image
    if frame.size != (1280,720):
        raise ValueError("Unexpected camera geometry")
    image = Image.new("RGB",(320,320))
    for i,roi in enumerate(PANELS):
        image.paste(frame.crop(roi),(0,i*160))
    return image


def restore(box):
    """Drop boundary-touching detections, including those spanning the seam."""
    x,y,r,b = box
    if not 0 < x < r < 320:
        return None
    for index,(left,top,_,_) in enumerate(PANELS):
        offset = 160*index
        if offset < y < b < offset+160:
            return [x+left,y+top-offset,r+left,b+top-offset]
    return None


CENTER = (448,96,768,416)


def fragments(box, panels=PANELS):
    """Map each portion separately. A seam-crossing box has no single source rectangle."""
    x,y,r,b = box
    parts = []
    offset = 0
    for index,(left,top,right,bottom) in enumerate(panels):
        end = offset+bottom-top
        a,c = max(y,offset),min(b,end)
        if a<c:
            parts.append(dict(panel=index,box=[left+x,top+a-offset,left+r,top+c-offset]))
        offset = end
    return parts


def project(output,panels):
    kept,rejected = [],[]
    for p in output:
        pieces = fragments(p.box,panels)
        if len(pieces)==1:
            part = pieces[0]
            x,y,r,b = part["box"]
            a,c,d,e = panels[part["panel"]]
            if a<x<r<d and c<y<b<e:
                kept.append(dict(box=part["box"],score=p.score))
                continue
        rejected.append(dict(packed=p.box,score=p.score,parts=pieces))
    return kept,rejected


def compare(targets, original, candidates, cutoff, panels=PANELS):
    # Lock the original assignments. Only evaluate new proposals against misses.
    assigned = match(targets,original)
    indices = [i for i in range(len(targets)) if i not in assigned]
    missing = [targets[i] for i in indices]
    kept = []
    for p in sorted(candidates,key=lambda p:p["score"],reverse=True):
        if p["score"] >= cutoff and all(iou(p["box"],q["box"]) < .45 for q in original+kept):
            kept.append(p)
    found = match(missing,kept)
    added = [indices[i] for i in found]
    small = {i for i,(x,y,r,b) in enumerate(targets) if (r-x)*(b-y) < 9216}
    contained = {i for i,(x,y,r,b) in enumerate(targets)
                 if any(a < x < r < c and d < y < b < e for a,d,c,e in panels)}
    return dict(targets=len(targets), original_hits=len(assigned), added=added,
                missing_in_panels=len(contained.intersection(indices)),
                small_misses=len(small.intersection(indices)), small_added=len(small.intersection(added)),
                extra_unmatched=len(kept)-len(added), possible_merges=scores(targets,kept)["possible_merges"],
                extra=kept)


def summarize(frames):
    result = {}
    for threshold in ("0.4","0.2"):
        rows = [frame["comparisons"][threshold] for frame in frames]
        counts = {k:sum(row[k] for row in rows) for k in
                  ("targets","original_hits","missing_in_panels","small_misses","small_added",
                   "extra_unmatched","possible_merges")}
        counts["added"] = sum(len(row["added"]) for row in rows)
        counts["hits"] = counts["original_hits"] + counts["added"]
        counts["suppressed"] = sum(sum(p["score"] >= float(threshold) for p in f["predictions"])
                                   - len(row["extra"]) for f,row in zip(frames,rows))
        result[threshold] = counts
    return result


def lift_shadows(image):
    """Fixed square-root curve on each RGB channel. No geometry changes."""
    return image.point([round(255*(i/255)**.5) for i in range(256)]*3)


def run(db, prefixes, *, shadows=False, drafts=None, center=False):
    from detection import Detector, MEGADETECTOR
    from profile_trial import available
    from raw_proposals import verify
    from snapshot_review import SnapshotGuard
    if not 1 <= len(prefixes) <= 5:
        raise ValueError("Select one to five reviewed training receipts")
    selected = []
    for prefix in prefixes:
        if len(prefix) < 8 or any(c not in "0123456789abcdef" for c in prefix):
            raise ValueError("Invalid receipt prefix")
        if drafts is not None:
            records = [d for d in drafts if d["source"].startswith(prefix)]
            if len(records)!=1 or records[0] in selected:
                raise ValueError("Expected one distinct draft")
            record = records[0]
            if record["state"] != ("complete" if record["targets"] else "empty"):
                raise ValueError("Inconsistent draft")
            selected.append(record)
            continue
        rows = db.execute("""SELECT s.record FROM scene_reviews s JOIN dataset_roles d
            ON d.kind='session' AND d.identifier=s.session AND d.split='train'
            WHERE s.session LIKE ? AND s.revision=(SELECT MAX(revision) FROM scene_reviews
            WHERE session=s.session)""",(prefix+"%",)).fetchall()
        if len(rows) != 1:
            raise ValueError("Need one matching training review")
        record = json.loads(rows[0][0])
        if record["state"] != "complete" or record["kind"] != "operator scene review" or record in selected:
            raise ValueError("Expected distinct reviewed scenes")
        selected.append(record)
    if shadows and center:
        raise ValueError("Select one layout")
    panels = (CENTER,) if center else PANELS
    guard = SnapshotGuard()

    def check():
        from fit_guard import healthy
        from broadcast_window import public_stats
        from host_pressure import obs_running
        def admission():
            available()
            if obs_running() and not healthy(public_stats(ROOT/"local/obs-counters.json")):
                raise RuntimeError("Broadcast health unavailable or degraded")
        admission()
        guard()
        admission()

    frames = []
    detector = None
    for record in selected:
        image, saved = verify(db,record,allow_empty=drafts is not None)
        if detector is None:
            detector = Detector(ROOT/"local/models/mdv6.onnx",snapshot_guard=check)
            if detector.checksum != MEGADETECTOR:
                raise ValueError("Unexpected model")
        view = lift_shadows(image) if shadows else image.crop(CENTER) if center else pack(image)
        output = detector.detect(view,threshold=.20)
        if shadows:
            predictions,rejected = [dict(box=p.box,score=p.score) for p in output],[]
        else:
            predictions,rejected = project(output,panels)
        comparisons = {str(t):compare(record["targets"],saved["detections"],predictions,t,panels)
                       for t in (.40,.20)}
        frames.append(dict(source=record["source"],annotation=digest(record),forward_ms=detector.forward_ms,
                           boundary_rejects=len(rejected), rejected=rejected, predictions=predictions,
                           comparisons=comparisons))
    return dict(timestamp=datetime.now(UTC).isoformat(),annotations=digest(selected),
                scope="draft" if drafts is not None else "operator",
                view="full-rgb-sqrt" if shadows else "rear-center" if center else "rear-panels", panels=[] if shadows else panels,
                backend=detector.backend,detector=detector.checksum,trace=detector.trace,frames=frames,
                summary=summarize(frames))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix",nargs="+")
    parser.add_argument("--shadows", action="store_true", help="Test a full frame with lifted shadows")
    parser.add_argument("--center",action="store_true")
    parser.add_argument("--drafts",type=Path)
    parser.add_argument("--config",type=Path,default=ROOT/"config.json")
    args = parser.parse_args()
    path = ROOT / json.loads(args.config.read_text())["database"]
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        print(json.dumps(run(db,args.prefix,shadows=args.shadows,center=args.center,drafts=json.loads(args.drafts.read_text()) if args.drafts else None)))
