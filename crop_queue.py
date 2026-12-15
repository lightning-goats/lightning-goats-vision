"""Local crop storage and revision history for the operator review queue."""

from datetime import datetime, timedelta
from hashlib import sha256
import json
import shutil
import struct


MAX_IMAGE = 256 * 1024
MAX_EDGE = 512
SCHEMA = """
CREATE TABLE IF NOT EXISTS crops (
    id TEXT PRIMARY KEY, image BLOB NOT NULL, provenance TEXT NOT NULL,
    label TEXT, revision INTEGER NOT NULL DEFAULT 0, updated TEXT
);
CREATE TABLE IF NOT EXISTS crop_events (
    crop_id TEXT NOT NULL, revision INTEGER NOT NULL, label TEXT, updated TEXT NOT NULL,
    PRIMARY KEY (crop_id, revision)
);
"""


def review_fields(row):
    item = dict(row)
    item["provenance"] = json.loads(item["provenance"])
    return item


class CropQueue:
    def __init__(self, connect, path, labels):
        self.connect = connect
        self.path = path
        self.labels = labels
        with connect() as db:
            db.executescript(SCHEMA)

    def add(self, image, provenance, quota, reserve):
        png_header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        if len(image) > MAX_IMAGE or len(image) < 33 or not image.startswith(png_header):
            raise ValueError("Crop must be a PNG of at most 256 KiB")
        width, height = struct.unpack(">II", image[16:24])
        if not 0 < min(width, height) <= max(width, height) <= MAX_EDGE:
            raise ValueError("Crop dimensions must be between 1 and 512 pixels")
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
            used = db.execute("SELECT COALESCE(SUM(length(image)), 0) FROM crops").fetchone()[0]
            if used + len(image) > quota or shutil.disk_usage(self.path.parent).free < reserve + MAX_IMAGE:
                raise ValueError("Crop collection storage limit reached")
            db.execute("INSERT INTO crops (id, image, provenance) VALUES (?, ?, ?)",
                       (crop_id, image, metadata))
        return crop_id, True

    def page(self, status=None, offset=0):
        predicates = {None: "1", "pending": "label IS NULL OR label = 'Defer'",
                      "reviewed": "label IS NOT NULL AND label <> 'Defer'"}
        if status not in predicates or not 0 <= offset <= 1_000_000:
            raise ValueError("Invalid queue filter")
        predicate = predicates[status]
        with self.connect() as db:
            return [review_fields(row) for row in db.execute(
                f"SELECT id, provenance, label, revision, updated FROM crops WHERE {predicate} "
                "ORDER BY rowid LIMIT 50 OFFSET ?", (offset,))]

    def review(self, crop_id):
        with self.connect() as db:
            row = db.execute("SELECT id, provenance, label, revision, updated FROM crops WHERE id = ?",
                             (crop_id,)).fetchone()
            return review_fields(row) if row else None

    def image(self, crop_id):
        with self.connect() as db:
            row = db.execute("SELECT image FROM crops WHERE id = ?", (crop_id,)).fetchone()
            return row[0] if row else None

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
