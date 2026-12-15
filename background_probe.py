"""Sample non-overlapping background regions from verified training receipts only."""

from datetime import datetime, UTC
from io import BytesIO
import json

from dashboard import ROOT, Store
from detector_dataset import examples, MAX_SCENES
from recognition import digest
from snapshot_archive import SNAPSHOT

REGIONS = {
    "tire": (360,298,548,486),
    "rear_gate": (660,60,920,320),
    "platform": (40,360,400,720),
    "fence_shadow": (900,320,1280,700),
    "shed": (0,40,304,344),
}


def clear(region, labels):
    """Keep a 16 pixel buffer around each annotated extent, including partial bodies."""
    left, top, right, bottom = region
    for _,x,y,w,h in labels:
        if not (round((x+w/2)*1280) <= left-16 or round((x-w/2)*1280) >= right+16 or
                round((y+h/2)*720) <= top-16 or round((y-h/2)*720) >= bottom+16):
            return False
    return True


def choose(samples):
    options = {name: [] for name in REGIONS}
    for s in samples:
        if (s["split"] != "train" or s["size"] != [1280,720] or
                SNAPSHOT.fullmatch(s["receipt"])[2] != "13"):
            continue
        for name, region in REGIONS.items():
            if clear(region, s["labels"]):
                options[name].append(s["session"])
    # Give scarce views first pick and reassign if another view needs their receipt.
    chosen = {}

    def assign(name, seen):
        for key in options[name]:
            if key in seen:
                continue
            seen.add(key)
            if key not in chosen or assign(chosen[key], seen):
                chosen[key] = name
                return True
        return False

    for name in sorted(options, key=lambda k: len(options[k])):
        assign(name, set())
    return chosen


def patches(store, manifest):
    from PIL import Image

    if len(manifest["samples"]) > MAX_SCENES:
        raise ValueError("Manifest capacity exceeded")
    chosen = choose(manifest["samples"])
    training = (s for s in manifest["samples"] if s["split"] == "train")
    for s,(raw,rows) in zip(training, examples(store, manifest, "train"), strict=True):
        key = s["session"]
        if key in chosen:
            name = chosen[key]
            region = REGIONS[name]
            if not clear(region,rows):
                raise ValueError("Region contains a target")
            with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
                yield key, name, image.crop(region).convert("RGB")


def probe(store, manifest):
    from detection import Detector, MEGADETECTOR
    from profile_trial import available
    from snapshot_review import SnapshotGuard

    guard = SnapshotGuard()

    def check():
        available()
        guard()
        available()

    detector = None
    frames = []
    for key,name,patch in patches(store,manifest):
        if detector is None:
            detector = Detector(ROOT/"local/models/mdv6.onnx",backend="cuda",snapshot_guard=check)
            if detector.checksum != MEGADETECTOR:
                raise ValueError("Unexpected detector")
        detections = detector.detect(patch,threshold=.05)
        frames.append(dict(source=key, region=name, forward_ms=detector.forward_ms,
                           detections=[dict(box=p.box,score=p.score) for p in detections]))
    if not frames:
        raise ValueError("No eligible training regions")
    return dict(timestamp=datetime.now(UTC).isoformat(), dataset=manifest["version"],
                regions=REGIONS, selection=digest([(f["source"],f["region"]) for f in frames]),
                detector=detector.checksum, trace=detector.trace, frames=frames,
                flagged={str(t):sum(any(p["score"] >= t for p in f["detections"])
                                    for f in frames) for t in (.05,.20,.30,.40)})


if __name__ == "__main__":
    config = json.loads((ROOT/"config.json").read_text())
    store = Store(ROOT/config["database"], config)
    manifest = json.loads((store.path.parent/"detector-dataset.json").read_text())
    print(json.dumps(probe(store,manifest)))
