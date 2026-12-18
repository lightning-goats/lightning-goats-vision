"""Version operator-reviewed scenes by reference within the configured retention policy."""

import argparse
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import time
from zoneinfo import ZoneInfo

from crop_queue import DEFAULT_RESERVE
from dashboard import ROOT, Store
from recognition import digest, SPLITS
from reviewed_dataset import freeze_scene_roles, save
from snapshot_archive import cutoff, describe, MAX_JPEG, SNAPSHOT, outside_targets
from scene_retention import enabled, inventory, REVIEW_DAYS

MAX_SCENES = 2048
MAX_MANIFEST = 4 * 1024**2


def deadlines(store):
    root = store.path.parent
    ordinary = cutoff(root)
    if not enabled(root):
        return ordinary, ordinary, None
    settings = root / "instar.json"
    days = json.loads(settings.read_text()).get("snapshot_days",7) if settings.exists() else 7
    keep, _ = inventory(root/"recordings/instar", store.path, days)
    return ordinary, time.time()-REVIEW_DAYS*86400, keep


def labels(targets, size):
    """Single-class YOLO rows. Empty reviews produce an explicit zero-length list."""
    w, h = size
    if not 0 < w*h <= 4_000_000 or len(targets) > 8:
        raise ValueError("Invalid dimensions or target count")
    rows = []
    for x, y, r, b in targets:
        if (not all(type(n) is int for n in (x,y,r,b)) or
                not 0 <= x < r <= w or not 0 <= y < b <= h or min(r-x,b-y) < 12):
            raise ValueError("Invalid review rectangle")
        rows.append([0, (x+r)/(2*w), (y+b)/(2*h), (r-x)/w, (b-y)/h])
    return rows


def latest(db):
    return db.execute("""SELECT s.session, s.record, r.split FROM scene_reviews s
        JOIN (SELECT session, MAX(revision) AS revision FROM scene_reviews GROUP BY session)
        USING (session, revision)
        JOIN dataset_roles r ON r.kind='session' AND r.identifier=s.session
        WHERE r.split IN ('train','validation') ORDER BY s.session""")


def check_annotations(store, manifest):
    """Reject training or validation scenes that omit a separately named animal."""
    selected = {s["session"] for s in manifest["samples"] if s["split"] in ("train","validation")}
    with store.connect() as db:
        db.execute("BEGIN")
        for session,raw,_ in latest(db):
            if session not in selected:
                continue
            if outside_targets(db,json.loads(raw)):
                raise ValueError("Named crop outside reviewed boxes. Check scene "+session[:8])


def retained_paths(store):
    root = store.path.parent
    oldest, extended, keep = deadlines(store)
    paths = {}
    for path in (root / "recordings/instar").glob("instar-*.jpg"):
        if keep is not None and path.name not in keep:
            continue
        info = describe(path, extended if keep is not None else oldest)
        if info:
            paths[info["session"], info["received"]] = path.name
    return paths


def reviewed_day(scene, session, days, split, zone):
    day = datetime.fromisoformat(scene["received"]).astimezone(zone).date().isoformat()
    if (days.get(day) != split or scene["source"] != session or
            scene["kind"] != "operator scene review" or
            scene["state"] != ("complete" if scene["targets"] else "empty")):
        raise ValueError("Inconsistent review or day assignment")
    return day


def scene_support(store):
    """Count retained reviews under already frozen roles without reading any pixels."""
    zone = ZoneInfo("America/Denver")
    days = json.loads((store.path.parent / "recording-days.json").read_text())
    paths = retained_paths(store)
    counts = {split: dict(frames=0, targets=0, empty=0, unavailable=0, omissions=0)
              for split in ("train", "validation")}
    dates = {split: set() for split in counts}
    with store.connect() as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if {"dataset_roles", "scene_reviews"} <= tables:
            frozen = dict(db.execute("SELECT identifier,split FROM dataset_roles WHERE kind='day'"))
            for session, raw, split in latest(db):
                scene = json.loads(raw)
                if scene["state"] == "unreviewed":
                    continue
                day = reviewed_day(scene, session, days, split, zone)
                if frozen.get(day) != split:
                    raise ValueError("Inconsistent frozen day")
                row = counts[split]
                if (session, scene["received"]) not in paths:
                    row["unavailable"] += 1
                    continue
                n = len(labels(scene["targets"], scene["frame_size"]))
                row["frames"] += 1
                row["targets"] += n
                row["empty"] += int(n == 0)
                row["omissions"] += int(bool(outside_targets(db, scene)))
                dates[split].add(day)
    return {split: row | {"days": len(dates[split])} for split, row in counts.items()}


def snapshot(store, days, timezone="America/Denver"):
    if not isinstance(days, dict) or not days or any(v not in SPLITS for v in days.values()):
        raise ValueError("Expected fixed day assignments")
    zone = ZoneInfo(timezone)
    paths = retained_paths(store)
    samples = []
    unavailable = 0
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        freeze_scene_roles(db, days, zone)
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='scene_reviews'").fetchone():
            for session, raw, split in latest(db):
                scene = json.loads(raw)
                if scene["state"] == "unreviewed":
                    continue
                day = reviewed_day(scene, session, days, split, zone)
                name = paths.get((session, scene["received"]))
                if not name:
                    unavailable += 1
                    continue
                if len(samples) >= MAX_SCENES:
                    raise ValueError("Scene manifest capacity exceeded")
                samples.append({"session": session, "revision": scene["revision"], "review": digest(scene),
                                "day": day, "split": split, "receipt": name, "size": scene["frame_size"],
                                "labels": labels(scene["targets"], scene["frame_size"])})
    data = {"schema": 1, "kind": "reviewed-goat-scenes", "timezone": timezone,
            "classes": ["goat"], "samples": samples}
    return data | {"version": digest(data), "unavailable": unavailable}


def examples(store, manifest, split, *, chronological=False):
    """Revalidate each selected review before yielding JPEG bytes and normalized labels."""
    from PIL import Image

    if (split not in ("train", "validation") or manifest.get("kind") != "reviewed-goat-scenes" or
            manifest.get("schema") != 1 or manifest.get("classes") != ["goat"]):
        raise ValueError("Expected a training or validation scene export")
    if digest({k:v for k,v in manifest.items() if k not in ("version","unavailable")}) != manifest["version"]:
        raise ValueError("Manifest changed")
    root = store.path.parent
    _, _, keep = deadlines(store)
    seen = set()
    zone = ZoneInfo(manifest["timezone"])
    samples = (s for s in manifest["samples"] if s["split"] == split)
    if chronological:
        samples = sorted(samples, key=lambda s: s["receipt"])
    for sample in samples:
        session = sample["session"]
        if session in seen:
            raise ValueError("Duplicate receipt")
        seen.add(session)
        name = sample["receipt"]
        if not SNAPSHOT.fullmatch(name):
            raise ValueError("Invalid receipt name")
        with store.connect() as db:
            db.execute("BEGIN")
            for kind, key in (("session", session), ("day", sample["day"])):
                row = db.execute("SELECT split FROM dataset_roles WHERE kind=? AND identifier=?", (kind,key)).fetchone()
                if not row or row[0] != split:
                    raise ValueError("Split mismatch")
            row = db.execute("SELECT record FROM scene_reviews WHERE session=? ORDER BY revision DESC LIMIT 1",
                             (session,)).fetchone()
            if not row or digest(json.loads(row[0])) != sample["review"]:
                raise ValueError("Scene changed. Refresh the export")
            scene = json.loads(row[0])
            if (scene["state"] != ("complete" if scene["targets"] else "empty") or
                    scene["source"] != session or scene["revision"] != sample["revision"] or
                    scene["kind"] != "operator scene review" or
                    datetime.fromisoformat(scene["received"]).astimezone(zone).date().isoformat() != sample["day"] or
                    scene["frame_size"] != sample["size"] or labels(scene["targets"], sample["size"]) != sample["labels"]):
                raise ValueError("Inconsistent scene")
        path = root / "recordings/instar" / name
        if keep is not None and name not in keep:
            raise ValueError("Receipt expired or outside reviewed budget")
        oldest = time.time()-REVIEW_DAYS*86400 if keep is not None and enabled(root) else cutoff(root)
        info = describe(path, oldest)
        if not info or info["session"] != session or info["received"] != scene["received"]:
            raise ValueError("Receipt expired or unavailable")
        with path.open("rb") as handle:
            raw = handle.read(MAX_JPEG+1)
        if len(raw) > MAX_JPEG or sha256(raw).hexdigest() != session:
            raise ValueError("Image digest mismatch")
        with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
            if list(image.size) != sample["size"]:
                raise ValueError("Image dimensions changed")
            image.verify()
        yield raw, sample["labels"]


def verify_training(store, manifest):
    """Read training examples once, keeping no decoded images or identity labels."""
    from PIL import Image
    count = empty = small = total = size = 0
    for raw, rows in examples(store, manifest, "train"):
        with Image.open(BytesIO(raw), formats=["JPEG"]) as frame:
            frame.load()
            width, height = frame.size
        count += 1
        size += len(raw)
        empty += int(not rows)
        total += len(rows)
        small += sum(100*round(w*width)*round(h*height) < width*height for _,x,y,w,h in rows)
    days = {row["day"] for row in manifest["samples"] if row["split"] == "train"}
    return dict(version=manifest["version"], frames=count, days=len(days), empty=empty,
                targets=total, small=small, larger=total-small, jpeg_bytes=size)


def export(store, days):
    target = store.path.parent / "detector-dataset.json"
    if shutil.disk_usage(target.parent).free < store.config.get("reserve_bytes", DEFAULT_RESERVE) + MAX_MANIFEST:
        raise OSError("Export would encroach on the recording reserve")
    manifest = snapshot(store, days)
    if len(json.dumps(manifest).encode()) + 1 > MAX_MANIFEST:
        raise ValueError("Scene manifest too large")
    save(target, manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--days", type=Path, default=ROOT / "local/recording-days.json")
    parser.add_argument("--verify-train", action="store_true",
                        help="Decode and check training images only, then count boxes by size")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    store = Store(ROOT / config["database"], config)
    data = export(store, json.loads(args.days.read_text()))
    report = {"version": data["version"], "unavailable": data["unavailable"],
              **{s: sum(row["split"] == s for row in data["samples"]) for s in ("train","validation")}}
    if args.verify_train:
        report["checked_training"] = verify_training(store, data)
    print(json.dumps(report))
