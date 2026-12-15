"""Audit repeated training views without copying images or changing scene reviews."""

from collections import deque
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json

from dashboard import ROOT, Store
from detector_dataset import examples, MAX_SCENES
from recognition import digest
from regions import iou
from snapshot_archive import SNAPSHOT


def views(store, manifest):
    from PIL import Image

    if len(manifest["samples"]) > MAX_SCENES:
        raise ValueError("Scene manifest capacity exceeded")
    samples = sorted((s for s in manifest["samples"] if s["split"] == "train"),
                     key=lambda s: s["receipt"])
    checked = examples(store, manifest, "train", chronological=True)
    for sample, (raw, rows) in zip(samples, checked, strict=True):
        with Image.open(BytesIO(raw), formats=["JPEG"]) as frame:
            thumb = frame.convert("RGB").resize((320,180), Image.Resampling.BILINEAR)
        boxes = [(x-w/2, y-h/2, x+w/2, y+h/2) for _,x,y,w,h in rows]
        stamp, channel, session = SNAPSHOT.fullmatch(sample["receipt"]).groups()
        yield (datetime.strptime(stamp, "%Y%m%dT%H%M%S%fZ"),
               (sample["day"], channel, sample["size"]), session, boxes, thumb)


def compare(boxes, image, previous, reference):
    """Require unambiguous one-to-one geometry. Measure each region in frame coordinates."""
    from PIL import ImageChops, ImageStat

    if not boxes or len(boxes) != len(previous):
        return None
    used = set()
    errors = []
    for box in boxes:
        matches = [i for i, other in enumerate(previous) if iou(box, other) >= .75]
        if len(matches) != 1 or matches[0] in used:
            return None
        index = matches[0]
        used.add(index)
        region = tuple(round((a+b)*scale/2)
                       for a,b,scale in zip(box,previous[index],image.size*2))
        if min(region[2]-region[0],region[3]-region[1]) < 3:
            return None
        delta = ImageChops.difference(image.crop(region), reference.crop(region))
        errors.append(sum(ImageStat.Stat(delta).mean)/3)
    return max(errors)


def plan(store, manifest, limit=15):
    if limit not in (15, 25):
        raise ValueError("Expected conservative or exploratory appearance threshold")
    history = deque(maxlen=32)
    kept, excluded = [], []
    total = skipped = empty = candidates = 0
    cells = [[0]*3 for _ in range(3)]
    for when, group, session, boxes, image in views(store, manifest):
        total += len(boxes)
        empty += not boxes
        best = None
        for then, key, other, previous, reference in reversed(history):
            if (when-then).total_seconds() > 1800:
                break
            if group != key:
                continue
            error = compare(boxes, image, previous, reference)
            if error is not None and (best is None or error < best[0]):
                best = error, other
        candidates += best is not None
        if best and best[0] <= limit:
            excluded.append(dict(session=session, reference=best[1], worst_mae=round(best[0],3)))
            skipped += len(boxes)
            continue
        for x,y,r,b in boxes:
            cells[int(1.5*(y+b))][int(1.5*(x+r))] += 1
        kept.append(session)
        history.append((when, group, session, boxes, image))
    summary = dict(frames=len(kept)+len(excluded), kept=len(kept), empty=empty,
                   targets=total, kept_targets=total-skipped, geometry_candidates=candidates,
                   retained_centers=cells)
    data = dict(schema=1, dataset=manifest["version"], limit=limit, summary=summary,
                sessions=kept, excluded=excluded)
    return data | {"version": digest(data)}


def training_examples(store, manifest, selection):
    """Recompute the conservative selection, then recheck receipts at consumption."""
    expected = plan(store, manifest)
    if expected != selection:
        raise ValueError("Stale or modified training selection")
    sessions = set(expected["sessions"])
    for raw, rows in examples(store, manifest, "train"):
        if sha256(raw).hexdigest() in sessions:
            yield raw, rows


if __name__ == "__main__":
    config = json.loads((ROOT/"config.json").read_text())
    store = Store(ROOT/config["database"], config)
    manifest = json.loads((store.path.parent/"detector-dataset.json").read_text())
    for limit in (15,25):
        result = plan(store, manifest, limit)
        print(json.dumps({k:v for k,v in result.items() if k not in ("sessions","excluded")}))
