"""Create a reproducible, synthetic reconciliation fixture for the browser."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import zlib

from recognition import NAMES, SPLITS, UNKNOWN


def png(color):
    def chunk(kind, value):
        return (struct.pack(">I", len(value)) + kind + value
                + struct.pack(">I", zlib.crc32(kind + value)))

    line = b"\0" + bytes(color) * 96
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 96, 64, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(line * 64))
            + chunk(b"IEND", b""))


def fixture(*, challenge=False):
    samples, embeddings, images = [], {}, {}
    for index, split in enumerate(SPLITS):
        if challenge and split == "holdout":
            continue
        day = f"2026-12-{index + 1:02d}"
        for label_index, label in enumerate(NAMES + UNKNOWN):
            image = png((15 + label_index * 32, 30 + index * 70, 155 if challenge else 115))
            crop_id = sha256(image).hexdigest()
            vector = [0.0] * 6
            if label in NAMES:
                vector[label_index] = 1.0
                vector[-1] = index * 0.18
                if challenge and split == "validation" and label == "Nova":
                    vector[0], vector[1], vector[-1] = .65, .75, 0
                if split == "holdout" and label == "Nova":
                    vector[0], vector[1] = 0.91, 0.42
            elif label == "Unknown":
                vector[0], vector[1] = 0.72, 0.69
            else:
                vector = None
            samples.append({"id": crop_id, "label": label, "split": split, "day": day,
                            "session": f"recognition-demo-{split}",
                            "related_group": f"recognition-demo-{split}-{label_index}"})
            embeddings[crop_id] = vector
            images[crop_id] = image
    return {"schema": 1, "synthetic": True, "embedding_revision": "injected-vectors-v1",
            "samples": samples}, embeddings, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--challenge",action="store_true",help="Validation-only unfamiliar-goat fixture")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    manifest, embeddings, images = fixture(challenge=args.challenge)
    for name, value in {"manifest": manifest, "embeddings": embeddings,
                        "permissive": {"minimum_similarity": 0.60 if args.challenge else 0.70, "margin": 0.08 if args.challenge else 0.12},
                        "strict": {"minimum_similarity": 0.98, "margin": 0.12}}.items():
        (args.folder / f"{name}.json").write_text(json.dumps(value, indent=2))
    for sample in manifest["samples"]:
        if sample["split"] != ("validation" if args.challenge else "holdout"):
            continue
        crop_id = sample["id"]
        (args.folder / f"{crop_id}.png").write_bytes(images[crop_id])
        provenance = {"source": "synthetic", "session": sample["session"],
                      "track": sample["related_group"], "captured_utc": sample["day"] + "T00:00:00Z"}
        (args.folder / f"{crop_id}.json").write_text(json.dumps(provenance))


if __name__ == "__main__":
    main()
