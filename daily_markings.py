"""Training-only audit of bright markings in daily Nova predictions."""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path

from coat_ridge import CONFIG
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import digest
from replay_inputs import read_crops
from reviewed_dataset import snapshot


def marking(rgb):
    """Count bright pixels with dark neighbors in at least three directions."""
    import numpy as np
    if rgb.shape != (64, 64, 3):
        raise ValueError("Expected 64 by 64 RGB")
    dark = rgb.max(axis=2) < 110
    bright = rgb.min(axis=2) >= 165
    # Ignore edges. Opposite sides of the crop must never count as neighbors.
    center = bright[6:-6, 6:-6]
    found = np.zeros_like(center)
    for radius in (3, 6):
        lo, hi = 6-radius, 6+radius
        neighbors = (dark[lo:lo+52, 6:-6], dark[hi:hi+52, 6:-6],
                     dark[6:-6, lo:lo+52], dark[6:-6, hi:hi+52])
        found |= np.count_nonzero(neighbors, axis=0) >= 3
    return int((found & center).sum())


def head_box(box, width, height):
    if (not isinstance(box, list) or len(box) != 4 or any(type(x) is not int for x in box)
            or not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height):
        raise ValueError("Invalid head annotation")
    return tuple(box)


def audit(store, folder, check, prior_boxes=None):
    import numpy as np
    from PIL import Image
    manifest, screen, trial, report = [
        json.loads((folder / (name + ".json")).read_text())
        for name in ("manifest", "similarity", "ridge-trial-base", "coat-ridge")]
    gallery, _ = partition(manifest, screen)
    metadata = trial["metadata"]
    if (trial.pop("checksum") != digest(trial) or trial["stage"] != "base"
            or metadata["selection"] != digest(gallery) or metadata["config"] != CONFIG
            or metadata["version"] != manifest["dataset_version"]
            or any(report[k] != v for k, v in metadata.items())
            or report["folds"] != trial["result"] | {"ranking": report["folds"]["ranking"]}):
        raise ValueError("Need matching completed training folds")

    def verify():
        check()
        days = json.loads((store.path.parent / "recording-days.json").read_text())
        if snapshot(store, days, "America/Denver") != manifest:
            raise ValueError("Changed reviews")

    verify()
    boxes = None
    if prior_boxes:
        previous = json.loads(prior_boxes.read_text())
        draft = json.loads((folder / "daily-head-drafts.json").read_text())
        claims = {s["id"] for s, p in zip(gallery, trial["result"]["predictions"], strict=True)
                  if p["daily"] and p["daily"][0] == "Nova"}
        if draft["selection"] != digest(gallery) or set(draft["items"]) != claims - set(previous):
            raise ValueError("Head annotations do not match training claims")
        boxes = previous | draft["items"]
    counts = defaultdict(Counter)
    for (row, raw), prediction in zip(read_crops(store, gallery, check),
                                      trial["result"]["predictions"], strict=True):
        claim = prediction["daily"]
        if boxes is not None:
            if not claim or claim[0] != "Nova":
                continue
            box = boxes[row["id"]]
            if box is None:
                counts[row["label"]]["unclear"] += 1
                continue
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            region = image if boxes is None else image.crop(head_box(box, *image.size))
            rgb = np.asarray(region.convert("RGB").resize((64, 64), Image.Resampling.BOX))
        evidence = marking(rgb) >= 8
        counts[row["label"]]["total"] += 1
        counts[row["label"]]["marked"] += evidence
        if claim and claim[0] == "Nova":
            counts[row["label"]]["nova"] += 1
            counts[row["label"]]["marked_nova"] += evidence
    verify()
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--guarded", action="store_true")
    parser.add_argument("--prior-boxes", type=Path, help="Restrict to annotated daily Nova heads")
    args = parser.parse_args()
    with diagnostic(args.guarded) as guard:
        config = json.loads((ROOT / "config.json").read_text())
        print(json.dumps(audit(Store(ROOT / config["database"], config), args.folder, guard, args.prior_boxes)))
