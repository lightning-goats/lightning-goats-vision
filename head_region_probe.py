"""Compare manually located heads with whole crops on the same training days."""
import argparse
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time

from coat_probe import coat_features, describe, evaluate
from coat_validation import partition
from dashboard import ROOT, Store
from fit_guard import diagnostic
from recognition import NAMES, digest
from reviewed_dataset import save, snapshot


def selection(gallery):
    if any(r["split"] != "train" for r in gallery):
        raise ValueError("Training only")
    def key(prefix, row):
        return sha256((prefix + row["id"]).encode()).digest()

    rows = []
    for name in NAMES:
        for day in sorted({r["day"] for r in gallery}):
            group = [r for r in gallery if r["label"] == name and r["day"] == day]
            rows.extend(sorted(group, key=lambda r: key("ears1", r))[:6])
    return sorted(rows, key=lambda r: key("region", r))


def features(raw, box):
    import numpy as np
    from PIL import Image

    with Image.open(BytesIO(raw), formats=["PNG"]) as image:
        if (not isinstance(box, list) or len(box) != 4 or any(type(x) != int for x in box)
                or not 0 <= box[0] < box[2] <= image.width
                or not 0 <= box[1] < box[3] <= image.height):
            raise ValueError("Invalid head region")
        patch = image.crop(box).convert("RGB").resize((48, 48), Image.Resampling.BOX)
        head = coat_features(np.asarray(patch, dtype=float))["combined"]
    whole = describe(raw)["combined"]
    return dict(whole=whole, head=head, fused=np.concatenate([whole, head]) / np.sqrt(2))


def compare(gallery, boxes, read, check):
    rows = selection(gallery)
    if set(boxes) != {r["id"] for r in rows}:
        raise ValueError("Expected an explicit box or null for every selected crop")
    samples, vectors = [], []
    for row in rows:
        key = row["id"]
        if boxes[key] is None:
            continue
        if len(samples) % 8 == 0:
            check()
        raw = read(key)
        if not raw or sha256(raw).hexdigest() != key:
            raise ValueError("Changed training image")
        samples.append(row)
        vectors.append(features(raw, boxes[key]))
    # Reuse the standard paired failure report for the fused descriptor.
    for vector in vectors:
        vector["combined"] = vector.pop("fused")
    scores = evaluate(samples, vectors, check)
    scores["fused"] = scores.pop("combined")
    return dict(selection=digest(boxes), selected=dict(Counter(r["label"] for r in rows)),
                support=dict(Counter(r["label"] for r in samples)),
                scores=scores)


def run(experiment, filename, description, *, paired=False, locator=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--guarded", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    with diagnostic(args.guarded) as check:
        start = time.monotonic()
        config = json.loads((ROOT / "config.json").read_text())
        store = Store(ROOT / config["database"], config)
        manifest = json.loads((folder / "manifest.json").read_text())
        gallery, _ = partition(manifest, json.loads((folder / "similarity.json").read_text()))
        boxes = json.loads((folder / "head-boxes.json").read_text())

        def verify():
            check()
            days = json.loads((store.path.parent / "recording-days.json").read_text())
            if snapshot(store, days, "America/Denver") != manifest:
                raise ValueError("Reviews changed")

        verify()
        extra = {}
        if paired:
            extra["rumps"] = json.loads((folder / "rump-boxes.json").read_text())
        if locator:
            extra.update(locator=json.loads((folder / "head-pair.json").read_text()),
                         version=manifest["dataset_version"])
        report = experiment(gallery, boxes, store.crops.image, check, **extra)
        verify()
        report.update(timestamp=datetime.now(UTC).isoformat(), elapsed_s=round(time.monotonic()-start, 3),
                      version=manifest["dataset_version"],
                      revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip())
        save(folder / filename, report)
        if "summary" in report:
            print(report["summary"])
            return
        for name, method in report["scores"].items():
            print(name, method["trials"][0], method["agreement"]["3"][3])


if __name__ == "__main__":
    run(compare, "head-regions.json", __doc__)
