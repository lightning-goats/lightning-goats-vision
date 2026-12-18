"""Freeze approved reviews by recording day, then optionally extract baseline features."""

import argparse
from contextlib import closing
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dashboard import ROOT, Store
from crop_queue import DEFAULT_RESERVE
from crop_similarity import SimilarityAudit, signature
from recognition import SPLITS, digest, split_membership


FEATURE_VERSION = "center-rgb-grid-v2"


def ensure_roles(db):
    db.execute("""CREATE TABLE IF NOT EXISTS dataset_roles (
        kind TEXT, identifier TEXT, split TEXT NOT NULL, PRIMARY KEY(kind, identifier)
    )""")


def freeze_receipt(db, days, zone, session, received):
    day = datetime.fromisoformat(received).astimezone(zone).date().isoformat()
    if day not in days:
        return
    if days[day] not in SPLITS:
        raise ValueError("Invalid day assignment")
    for kind, identifier in (("day", day), ("session", session)):
        db.execute("INSERT OR IGNORE INTO dataset_roles VALUES (?, ?, ?)", (kind, identifier, days[day]))
        role = db.execute("SELECT split FROM dataset_roles WHERE kind=? AND identifier=?",
                          (kind, identifier)).fetchone()
        if role["split"] != days[day]:
            raise ValueError(f"Previously assigned {kind} must remain in {role['split']}")


def freeze_scene_roles(db, days, zone):
    ensure_roles(db)
    # Empty scenes and missed animals may never produce an identity crop.
    # Freeze their receipt roles here without including any pixels in the manifest.
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    queries = []
    if "scene_reviews" in tables:
        queries.append("""SELECT session, json_extract(record, '$.received')
                          FROM scene_reviews WHERE revision=1""")
    if "snapshot_runs" in tables:
        queries.append("SELECT checksum, json_extract(report, '$.received') FROM snapshot_runs")
    for query in queries:
        rows = db.execute(query)
        for session, received in rows:
            freeze_receipt(db, days, zone, session, received)


def snapshot(store, days, timezone):
    if not isinstance(days, dict) or not days or any(split not in SPLITS for split in days.values()):
        raise ValueError("Supply a map from recording days to train, validation or holdout")
    zone = ZoneInfo(timezone)
    samples = []
    for item in store.crops.export()["samples"]:
        if not item["training_eligible"]:
            continue
        meta = item["provenance"]
        day = datetime.fromisoformat(meta["captured_utc"]).astimezone(zone).date().isoformat()
        if day not in days:
            raise ValueError(f"Assign recording day {day} before building the dataset")
        samples.append({
            "id": item["id"], "label": item["label"], "revision": item["revision"],
            "reviewed_utc": item["updated"], "session": meta["session"], "track": meta["track"],
            "captured_utc": meta["captured_utc"], "timestamp_basis": meta.get("timestamp_basis", "unspecified"),
            "day": day, "split": days[day],
            "related_group": meta.get("related_group", digest([meta["session"], meta["track"]])),
        })
    if not samples:
        raise ValueError("No reviewed, approved recording crops available")
    manifest = {"schema": 1, "synthetic": False, "input_kind": "reviewed-crops",
                "timezone": timezone, "embedding_revision": FEATURE_VERSION, "samples": samples}
    split_membership(manifest)
    # Keep previous holdout groups out of training even after a correction or re-import.
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        freeze_scene_roles(db, days, zone)
        for sample in samples:
            for field in ("day", "session", "related_group", "id"):
                key = field, sample[field]
                previous = db.execute("SELECT split FROM dataset_roles WHERE kind=? AND identifier=?", key).fetchone()
                if previous and previous["split"] != sample["split"]:
                    raise ValueError(f"Previously assigned {field} must remain in {previous['split']}")
                db.execute("INSERT OR IGNORE INTO dataset_roles VALUES (?, ?, ?)", (*key, sample["split"]))
    return manifest | {"dataset_version": digest(manifest)}


def features(png):
    """Fixed descriptor. Reduce background influence by discarding the outer eighth."""
    from PIL import Image

    with Image.open(BytesIO(png), formats=["PNG"]) as crop:
        w, h = crop.size
        interior = crop.crop((w // 8, h // 8, w - w // 8, h - h // 8))
        small = interior.convert("RGB").resize((8, 8), Image.Resampling.BOX)
        # Complementary channels keep solid black samples nonzero under cosine normalization.
        vector = [v for channel in small.tobytes() for v in (channel, 255 - channel)]
        return vector, signature(crop)


def extract(store, manifest, final=False, checkpoint=None, audit_path=None):
    split_membership(manifest)
    if manifest["embedding_revision"] != FEATURE_VERSION:
        raise ValueError("Export a fresh manifest for the current extractor")
    audit = SimilarityAudit()
    embeddings = {}
    ordered = sorted(manifest["samples"],key=lambda s:(datetime.fromisoformat(s["captured_utc"]),s["id"]))
    for index, sample in enumerate(ordered):
        if checkpoint and index % 8 == 0:
            checkpoint()
        if sample["split"] == "holdout" and not final:
            continue
        crop = store.crops.image(sample["id"])
        if not crop or sha256(crop).hexdigest() != sample["id"]:
            raise ValueError("Stored crop no longer matches manifest")
        vector, fingerprint = features(crop)
        audit.add(sample, fingerprint, checkpoint)
        embeddings[sample["id"]] = None if sample["id"] in audit.repeated else vector
    if audit_path is not None:
        save(audit_path, audit.report() | {"dataset_version":manifest["dataset_version"], "final":final,
                                           "embedding_digest":digest(embeddings)})
    if audit.counts["cross_split"]:
        raise ValueError("Possible repeated crops across splits. Inspect the local similarity report")
    return embeddings


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(data, handle, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def backup(store, manifest):
    """Replace one local recovery copy only after verifying the frozen reviews."""
    folder = store.path.parent / "backups"
    folder.mkdir(mode=0o700, exist_ok=True)
    target = folder / "verified-latest.sqlite3"
    with store.connect() as source:
        pages = source.execute("PRAGMA page_count").fetchone()[0]
        size = source.execute("PRAGMA page_size").fetchone()[0]
        reserve = store.config.get("reserve_bytes", DEFAULT_RESERVE)
        if shutil.disk_usage(folder).free - pages * size < reserve:
            raise OSError("Backup would encroach on the recording reserve")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            with closing(sqlite3.connect(temporary)) as copy:
                source.backup(copy, pages=128)
                if copy.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                    raise ValueError("Backup integrity check failed")
                copy.row_factory = sqlite3.Row
                eligible = [r["id"] for r in store.crops.export_samples(copy) if r["training_eligible"]]
                if eligible != [r["id"] for r in manifest["samples"]]:
                    raise ValueError("Backup membership differs from the frozen review. Export again")
                for sample in manifest["samples"]:
                    row = copy.execute("SELECT label, revision, image FROM crops WHERE id=?",
                                       (sample["id"],)).fetchone()
                    if (not row or row[:2] != (sample["label"], sample["revision"])
                            or sha256(row[2]).hexdigest() != sample["id"]):
                        raise ValueError("Backup differs from the frozen review. Export again")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.example.json")
    parser.add_argument("--days", required=True, type=Path, help="Map each recording day to its fixed split")
    parser.add_argument("--timezone", default="America/Denver", help="Recording calendar timezone")
    parser.add_argument("--extract", action="store_true", help="Extract baseline features")
    parser.add_argument("--backup", action="store_true", help="Verify and refresh the local SQLite backup")
    parser.add_argument("--final", action="store_true", help="Include holdout features for locked evaluation")
    args = parser.parse_args()
    if args.final and not args.extract:
        parser.error("--final requires --extract")
    try:
        config = json.loads(args.config.read_text())
        store = Store(ROOT / config["database"], config)
        manifest = snapshot(store, json.loads(args.days.read_text()), args.timezone)
        folder = store.path.parent / "datasets" / manifest["dataset_version"]
        save(folder / "manifest.json", manifest)
        if args.backup:
            backup(store, manifest)
        if args.extract:
            filename = "final-embeddings.json" if args.final else "embeddings.json"
            report = folder / ("final-similarity.json" if args.final else "similarity.json")
            save(folder / filename, extract(store, manifest, args.final, audit_path=report))
        print(json.dumps({"folder": str(folder), "counts": {
            split: len(members) for split, members in split_membership(manifest).items()}}))
    except (ValueError, OSError, KeyError, ZoneInfoNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
