"""Local crop storage and revision history for the operator review queue."""

from datetime import datetime, timedelta
from hashlib import sha256
import json
import shutil
import struct


MAX_IMAGE = 256 * 1024
MAX_EDGE = 512
MAX_CONTEXT = 768 * 1024
DEFAULT_QUOTA = 256 * 1024**2
DEFAULT_RESERVE = 10 * 1024**3
CONDITIONS = ("near", "far", "side", "front", "shadow", "group", "partial", "feeding")
SCHEMA = """
CREATE TABLE IF NOT EXISTS crops (
    id TEXT PRIMARY KEY, image BLOB NOT NULL, provenance TEXT NOT NULL,
    label TEXT, revision INTEGER NOT NULL DEFAULT 0, updated TEXT
);
CREATE TABLE IF NOT EXISTS crop_events (
    crop_id TEXT NOT NULL, revision INTEGER NOT NULL, label TEXT, updated TEXT NOT NULL,
    PRIMARY KEY (crop_id, revision)
);
CREATE TABLE IF NOT EXISTS crop_context (
    crop_id TEXT PRIMARY KEY REFERENCES crops(id), image BLOB NOT NULL
);
"""


def review_fields(row):
    item = dict(row)
    item["provenance"] = json.loads(item["provenance"])
    return item


def validate_png(image, byte_limit, edge_limit):
    png_header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    if len(image) > byte_limit or len(image) < 33 or not image.startswith(png_header):
        raise ValueError(f"Expected a PNG of at most {byte_limit} bytes")
    width, height = struct.unpack(">II", image[16:24])
    if not 0 < min(width, height) <= max(width, height) <= edge_limit:
        raise ValueError(f"Image dimensions must be between 1 and {edge_limit} pixels")


def payload_bytes(db):
    return db.execute("""
        SELECT COALESCE((SELECT SUM(length(image)) FROM crops), 0)
             + COALESCE((SELECT SUM(length(image)) FROM crop_context), 0)
    """).fetchone()[0]


class CropQueue:
    def __init__(self, connect, path, labels):
        self.connect = connect
        self.path = path
        self.labels = labels
        with connect() as db:
            db.executescript(SCHEMA)

    def add(self, image, provenance, quota, reserve, *, context=None):
        validate_png(image, MAX_IMAGE, MAX_EDGE)
        if context is not None:
            validate_png(context, MAX_CONTEXT, 1280)
        conditions = provenance.get("conditions", [])
        if not isinstance(conditions, list) or any(tag not in CONDITIONS for tag in conditions):
            raise ValueError("Unsupported crop conditions")
        required = ("source", "session", "track", "captured_utc")
        if any(not isinstance(provenance.get(key), str) or not provenance[key].strip()
               for key in required):
            raise ValueError("Crop requires source, session, track and captured_utc")
        if provenance["source"] not in ("synthetic", "approved-recording"):
            raise ValueError("Use synthetic or approved-recording provenance")
        captured_at = datetime.fromisoformat(provenance["captured_utc"])
        if captured_at.utcoffset() != timedelta(0):
            raise ValueError("captured_utc must include a UTC offset")
        metadata = json.dumps(provenance, sort_keys=True)
        if len(metadata) > 4096:
            raise ValueError("Crop metadata exceeds 4096 characters")
        crop_id = sha256(image).hexdigest()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM crops WHERE id = ?", (crop_id,)).fetchone():
                return crop_id, False
            extra = len(image) + len(context or b"")
            free = shutil.disk_usage(self.path.parent).free
            if payload_bytes(db) + extra > quota or free < reserve + extra + MAX_IMAGE:
                raise ValueError("Crop collection storage limit reached")
            db.execute("INSERT INTO crops (id, image, provenance) VALUES (?, ?, ?)",
                       (crop_id, image, metadata))
            if context is not None:
                db.execute("INSERT INTO crop_context VALUES (?, ?)", (crop_id, context))
        return crop_id, True

    def page(self, status=None, offset=0, identity=None, source=None, score=None):
        predicates = {None: "1", "pending": "label IS NULL OR label = 'Defer'",
                      "reviewed": "label IS NOT NULL AND label <> 'Defer'"}
        if status not in predicates or not 0 <= offset <= 1_000_000:
            raise ValueError("Invalid queue filter")
        if identity is not None and identity not in self.labels:
            raise ValueError("Invalid identity")
        if source not in (None, "approved-recording", "synthetic"):
            raise ValueError("Invalid crop source")
        filters = [f"({predicates[status]})"]
        values = []
        if identity is not None:
            filters.append("label = ?")
            values.append(identity)
        if source is not None:
            filters.append("json_extract(provenance, '$.source') = ?")
            values.append(source)
        if score is not None:
            comparison = {"low": "< 0.5", "high": ">= 0.5", "missing": "IS NULL"}
            if score not in comparison:
                raise ValueError("Invalid detector score filter")
            filters.append("json_extract(provenance, '$.score') " + comparison[score])
        with self.connect() as db:
            return [review_fields(row) for row in db.execute(
                "SELECT id, provenance, label, revision, updated FROM crops WHERE "
                + " AND ".join(filters) +
                " ORDER BY json_extract(provenance, '$.source'), rowid LIMIT 50 OFFSET ?",
                [*values, offset])]

    def review(self, crop_id):
        with self.connect() as db:
            row = db.execute("SELECT id, provenance, label, revision, updated, "
                             "EXISTS(SELECT 1 FROM crop_context WHERE crop_id = crops.id) AS has_context "
                             "FROM crops WHERE id = ?",
                             (crop_id,)).fetchone()
            if not row:
                return None
            history = [dict(event) for event in db.execute(
                "SELECT revision, label, updated FROM crop_events WHERE crop_id = ? "
                "ORDER BY revision DESC LIMIT 10", (crop_id,))]
            return review_fields(row) | {"history": history}

    def image(self, crop_id, *, context=False):
        with self.connect() as db:
            query = "SELECT image FROM crop_context WHERE crop_id = ?" if context else (
                "SELECT image FROM crops WHERE id = ?")
            row = db.execute(query, (crop_id,)).fetchone()
            return row[0] if row else None

    def summary(self, names, quota, reserve):
        counts = {name: 0 for name in names}
        days = {name: set() for name in names}
        missing = {name: set(CONDITIONS) for name in names}
        recorded = pending = synthetic = 0
        with self.connect() as db:
            db.execute("BEGIN")
            used = payload_bytes(db)
            for row in db.execute("SELECT label, provenance FROM crops"):
                meta = json.loads(row["provenance"])
                if meta["source"] != "approved-recording":
                    synthetic += 1
                    continue
                recorded += 1
                name = row["label"]
                if name in (None, "Defer"):
                    pending += 1
                if name in counts:
                    counts[name] += 1
                    days[name].add(meta["captured_utc"][:10])
                    missing[name].difference_update(meta.get("conditions", []))
        free = shutil.disk_usage(self.path.parent).free
        goats = {name: {"verified": counts[name], "days": len(days[name]),
                        "missing_conditions": sorted(missing[name])} for name in names}
        return {"goats": goats, "initial_target": 200, "recorded": recorded,
                "pending": pending, "synthetic": synthetic, "used_bytes": used,
                "quota_bytes": quota, "free_bytes": free, "reserve_bytes": reserve}

    def edit(self, crop_id, label, revision, updated, undo=False):
        if type(revision) is not int or revision < 0 or (not undo and label not in self.labels):
            raise ValueError("Invalid label or revision")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT id, provenance, label, revision, updated FROM crops WHERE id = ?",
                             (crop_id,)).fetchone()
            if row is None:
                return 404, {"error": "Crop unavailable"}
            item = review_fields(row)
            if item["revision"] != revision:
                return 409, item
            if undo:
                if revision == 0:
                    raise ValueError("No edit to undo")
                previous = db.execute(
                    "SELECT label FROM crop_events WHERE crop_id = ? AND revision = ?",
                    (crop_id, revision - 1)).fetchone()
                label = previous["label"] if previous else None
            revision += 1
            db.execute("UPDATE crops SET label = ?, revision = ?, updated = ? WHERE id = ?",
                       (label, revision, updated, crop_id))
            db.execute("INSERT INTO crop_events VALUES (?, ?, ?, ?)",
                       (crop_id, revision, label, updated))
        return 200, item | {"label": label, "revision": revision, "updated": updated}

    def export(self):
        with self.connect() as db:
            samples = [review_fields(row) for row in db.execute(
                "SELECT id, provenance, label, revision, updated FROM crops "
                "WHERE label IS NOT NULL AND label <> 'Defer' ORDER BY id")]
        for sample in samples:
            sample["training_eligible"] = sample["provenance"]["source"] == "approved-recording"
        manifest = {"schema": 1, "samples": samples}
        return manifest | {"dataset_version": sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()}
