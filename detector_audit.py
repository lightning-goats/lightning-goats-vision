"""Evaluate detector hits on previously marked training targets without reading any images."""

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

from recognition import NAMES, digest, split_membership
from regions import iou

ROOT = Path(__file__).resolve().parent


def match(targets, proposals):
    """Maximum one-to-one matches at IoU >= 0.50. A merged box can earn only one hit."""
    eligible = []
    for target in targets:
        ranked = sorted(((iou(target, p["box"]), i) for i, p in enumerate(proposals)), reverse=True)
        eligible.append([i for overlap, i in ranked if overlap >= 0.50])
    taken = {}

    def assign(row, seen):
        for col in eligible[row]:
            if col in seen:
                continue
            seen.add(col)
            if col not in taken or assign(taken[col], seen):
                taken[col] = row
                return True
        return False

    for row in range(len(targets)):
        assign(row, set())
    return {row: col for col, row in taken.items()}


def audit(db, manifest):
    expected = digest({k: v for k, v in manifest.items() if k != "dataset_version"})
    if expected != manifest["dataset_version"] or manifest["synthetic"]:
        raise ValueError("Expected an unchanged reviewed manifest")
    by_session = defaultdict(list)
    for sample in split_membership(manifest)["train"]:
        if sample["label"] in NAMES:
            by_session[sample["session"]].append(sample)
    groups = defaultdict(list)
    for session, samples in by_session.items():
        result = db.execute("SELECT report FROM snapshot_runs WHERE checksum=?", (session,)).fetchone()
        if not result:
            continue
        report = json.loads(result[0])
        if "detections" not in report:
            continue
        marked = []
        for sample in samples:
            record = db.execute("SELECT provenance, label, revision FROM crops WHERE id=?",
                                (sample["id"],)).fetchone()
            if not record or tuple(record[1:]) != (sample["label"], sample["revision"]):
                raise ValueError("Reviews changed. Export a fresh manifest")
            meta = json.loads(record[0])
            if (meta.get("origin") == "instar-manual" and meta["session"] == session and
                    datetime.fromisoformat(sample["reviewed_utc"]) < datetime.fromisoformat(report["processed"])):
                marked.append((sample["id"], meta["box"]))
        if not marked:
            continue
        views = [(report["threshold"], report["detections"])]
        comparison = report.get("comparison")
        if comparison and not comparison["truncated"]:
            views.append((comparison["threshold"], report["detections"] + comparison["extra"]))
        for threshold, detections in views:
            matches = match([box for _, box in marked], detections)
            key = (report["detector"], report["backend"], threshold)
            groups[key].append({"session": session, "targets": len(marked), "hits": len(matches),
                                "missed_crops": [crop for i, (crop, _) in enumerate(marked) if i not in matches],
                                "other_proposals": len(detections) - len(matches)})
    return {"dataset_version": expected, "iou": 0.5, "split": "train",
            "scope": "Previously hand-drawn targets only. Other proposals have unknown ground truth.",
            "runs": [{"detector": model, "backend": backend, "threshold": threshold,
                      "targets": sum(f["targets"] for f in frames), "hits": sum(f["hits"] for f in frames),
                      "frames": frames} for (model, backend, threshold), frames in sorted(groups.items())]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args()
    path = ROOT / json.loads(args.config.read_text())["database"]
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        print(json.dumps(audit(db, json.loads(args.manifest.read_text())), indent=2))
