"""Review already saved stills without contacting a camera or running a detector."""

from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
import json
import re
from threading import Lock
import time

from crop_queue import DEFAULT_QUOTA, DEFAULT_RESERVE, MAX_CONTEXT, MAX_IMAGE
from regions import iou, padded_box, thumbnail
from recognition import NAMES

MAX_JPEG = 8 * 1024**2
MAX_PREVIEW = 512 * 1024
SNAPSHOT = re.compile(r"instar-(\d{8}T\d{12}Z)-(11|12|13)-([a-f0-9]{64})\.jpg")
PAGE_SIZE = 24
image_lock = Lock()


def cutoff(root):
    # Do not serve an expired image between cleanup passes.
    settings = root / "instar.json"
    days = json.loads(settings.read_text()).get("snapshot_days", 7) if settings.exists() else 7
    if type(days) is not int or days < 1:
        raise ValueError("Invalid retention")
    return time.time() - 86400 * days


def describe(path, oldest):
    match = SNAPSHOT.fullmatch(path.name)
    if not match or path.is_symlink() or not path.is_file():
        return None
    stamp, channel, checksum = match.groups()
    received = datetime.strptime(stamp, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=UTC)
    if received.timestamp() < oldest or path.stat().st_size > MAX_JPEG:
        return None
    return {"id": path.name, "received": received.isoformat(), "channel": int(channel),
            "session": checksum}


def listing(root, offset, include=None):
    if not 0 <= offset <= 1_000_000:
        raise ValueError("Invalid offset")
    folder = root / "recordings" / "instar"
    oldest = cutoff(root)
    files = []
    for path in sorted(folder.glob("instar-*.jpg"), reverse=True):
        try:
            info = describe(path, oldest)
        except (ValueError, OSError):
            continue
        if info and (include is None or include(info)):
            files.append(info)
        if len(files) > offset + PAGE_SIZE:
            break
    return {"items": files[offset:offset + PAGE_SIZE], "more": len(files) > offset + PAGE_SIZE,
            "previous": max(0, offset - PAGE_SIZE)}


class SceneChanged(ValueError):
    pass


def saved_target(store, info, size, selection):
    """Resolve a numbered target from the current saved revision under the still request lock."""
    revision, number = selection["scene_revision"], selection["scene_number"]
    if type(revision) is not int or revision < 1 or type(number) is not int or not 1 <= number <= 8:
        raise ValueError("Invalid saved target")
    with store.connect() as db:
        exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scene_reviews'").fetchone()
        row = exists and db.execute("""SELECT record FROM scene_reviews WHERE session=?
            ORDER BY revision DESC LIMIT 1""",(info["session"],)).fetchone()
    record = json.loads(row[0]) if row else {}
    if (record.get("revision") != revision or record.get("state") != "complete"
            or record["source"] != info["session"] or record["received"] != info["received"]
            or record["frame_size"] != list(size) or number > len(record["targets"])):
        raise SceneChanged
    return tuple(record["targets"][number-1]), {
        "scene_revision":revision, "scene_number":number, "scene_assisted":record.get("assisted",False)}


def review_image(store, filename, selection=None, *, proposed=False):
    """A selection is a rectangle in ten-thousandths of the uncropped image."""
    from PIL import Image

    if not SNAPSHOT.fullmatch(filename):
        raise FileNotFoundError
    root = store.path.parent
    path = root / "recordings" / "instar" / filename
    info = describe(path, cutoff(root))
    if not info:
        raise FileNotFoundError
    with path.open("rb") as source:
        raw = source.read(MAX_JPEG + 1)
    if len(raw) > MAX_JPEG or sha256(raw).hexdigest() != info["session"]:
        raise FileNotFoundError
    with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
        if image.width * image.height > 4_000_000 or image.mode != "RGB":
            raise ValueError("Unsupported image")
        if selection is None:
            image.thumbnail((960, 540), Image.Resampling.BILINEAR)
            result = BytesIO()
            image.save(result, "JPEG", quality=78)
            if result.tell() > MAX_PREVIEW:
                raise ValueError("Oversized preview")
            return result.getvalue()

        provenance = {}
        if "scene_revision" in selection:
            box, provenance = saved_target(store, info, image.size, selection)
        else:
            rect = selection["box"]
            if (not isinstance(rect, list) or len(rect) != 4 or
                    any(type(n) is not int or not 0 <= n <= 10000 for n in rect)):
                raise ValueError("Invalid box")
            box = tuple(round(n * edge / 10000) for n, edge in zip(rect, image.size * 2))
        if min(box[2] - box[0], box[3] - box[1]) < 12:
            raise ValueError("Select at least twelve source pixels per side")
        crop_box = padded_box(box, image.size, 0.08)
        surroundings = padded_box(box, image.size, 0.6)
        meta = {
            "source": "approved-recording", "origin": "instar-manual", "channel": info["channel"],
            "captured_utc": info["received"], "timestamp_basis": "received",
            "session": info["session"], "track": "manual-" + sha256(str(box).encode()).hexdigest()[:10],
            "frame_size": image.size, "box": box, "crop_box": crop_box, "context_box": surroundings,
            "conditions": selection.get("conditions", []), **provenance,
        }
        if proposed:
            meta.update(origin="instar-snapshot", proposal="visual inspection",
                        queued_utc=datetime.now(UTC).isoformat())
        crop = thumbnail(image.crop(crop_box), 320, MAX_IMAGE)
        context = thumbnail(image.crop(surroundings), 448, MAX_CONTEXT)
    crop_id, added = store.crops.add(crop, meta, store.config.get("crop_quota_bytes", DEFAULT_QUOTA),
                                     store.config.get("reserve_bytes", DEFAULT_RESERVE), context=context)
    item = store.crops.review(crop_id)
    if item is None or item["provenance"]["session"] != meta["session"]:
        raise ValueError("Crop already exists on another frame")
    return {"id": crop_id, "added": added}


def draft_targets(db, root):
    """Offer local provisional extents only on previously assigned training receipts."""
    source = root / "scene-drafts.json"
    if not source.is_file() or source.is_symlink() or source.stat().st_size > 256*1024:
        return {}
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='dataset_roles'").fetchone():
        return {}
    try:
        with source.open("rb") as stream:
            records = json.loads(stream.read(256*1024+1))
        return {r["source"]: r["targets"] for r in records if r["state"] == "complete"}
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def drafts(db, root, items, targets=None):
    from zoneinfo import ZoneInfo
    if targets is None:
        targets = draft_targets(db, root)
    result = {}
    for item in items:
        session = item["session"]
        if session not in targets or item["channel"] != 13:
            continue
        day = datetime.fromisoformat(item["received"]).astimezone(ZoneInfo("America/Denver")).date().isoformat()
        if not all(db.execute("SELECT 1 FROM dataset_roles WHERE kind=? AND identifier=? AND split='train'",
                              (kind,key)).fetchone() for kind,key in (("day",day),("session",session))):
            continue
        boxes = targets[session]
        if (isinstance(boxes, list) and 1 <= len(boxes) <= 8 and
                all(isinstance(b,list) and len(b)==4 and all(type(n) is int for n in b)
                    and 0 <= b[0] < b[2] <= 1280 and 0 <= b[1] < b[3] <= 720
                    and min(b[2]-b[0],b[3]-b[1]) >= 12 for b in boxes)):
            result[session] = [[round(n*10000/edge) for n,edge in zip(box,(1280,720)*2)] for box in boxes]
    return result


def outside_targets(db, scene):
    """Return crop references for separately named animals with no box intersection."""
    if scene.get("kind") != "operator scene review" or scene.get("state") not in ("complete","empty"):
        return []
    rows = db.execute("""SELECT id,label,provenance FROM crops WHERE
        json_extract(provenance,'$.source')='approved-recording' AND
        json_extract(provenance,'$.session')=? ORDER BY id""",(scene["source"],))
    results = []
    for key,label,raw in rows:
        if label not in NAMES:
            continue
        meta = json.loads(raw)
        if (meta.get("origin") in ("instar-manual","instar-snapshot")
                and meta.get("captured_utc")==scene["received"]
                and meta.get("frame_size")==scene["frame_size"] and meta.get("box")
                and not any(iou(meta["box"],t)>0 for t in scene["targets"])):
            results.append(dict(id=key,box=meta["box"]))
    return results


def training_scene(db, item, record):
    from zoneinfo import ZoneInfo
    if (record.get("received") != item["received"] or record.get("source") != item["session"]
            or not db.execute("SELECT 1 FROM sqlite_master WHERE name='dataset_roles'").fetchone()):
        return False
    day = datetime.fromisoformat(item["received"]).astimezone(ZoneInfo("America/Denver")).date().isoformat()
    return all(db.execute("SELECT 1 FROM dataset_roles WHERE kind=? AND identifier=? AND split='train'",
                          pair).fetchone() for pair in (("day",day),("session",item["session"])))


def omission_guides(db, item, record):
    return outside_targets(db,record)[:8] if training_scene(db,item,record) else []


def detector_errors(db, item, record):
    """Show only the original saved predictions for a reviewed training receipt."""
    from scene_audit import discrepancies
    if (record.get("kind") != "operator scene review" or record.get("state") not in ("complete","empty")
            or not training_scene(db,item,record)
            or not db.execute("SELECT 1 FROM sqlite_master WHERE name='snapshot_runs'").fetchone()):
        return None
    row = db.execute("SELECT report FROM snapshot_runs WHERE checksum=?",(item["session"],)).fetchone()
    if not row:
        return None
    report = json.loads(row[0])
    boxes = report.get("detections")
    cutoff = report.get("threshold")
    if (report.get("received")!=item["received"] or report.get("channel")!=item["channel"]
            or type(cutoff) not in (float,int) or not 0 <= cutoff <= 1
            or not isinstance(boxes,list) or len(boxes)!=report.get("proposals")):
        return None
    width,height = record["frame_size"]
    for prediction in boxes:
        box = prediction.get("box") if isinstance(prediction,dict) else None
        if (not isinstance(box,list) or len(box)!=4 or any(type(n) is not int for n in box)
                or not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height):
            return None
    errors = discrepancies(record["targets"],boxes)
    return errors | {"threshold":cutoff} if any(errors.values()) else None


def stageable(db, info, guides):
    """Keep inspection available even for duplicate or conflicting reviews."""
    from crop_queue import review_fields, review_groups
    rows = [review_fields(row) for row in db.execute("""
        SELECT id, label, revision, provenance FROM crops
        WHERE json_extract(provenance,'$.source')='approved-recording'
          AND json_extract(provenance,'$.session')=?""", (info["session"],))]
    conflicts, duplicates = review_groups(rows, NAMES, db)
    excluded = set(duplicates) | {key for group in conflicts for key in group["ids"]}
    eligible = {g["id"] for g in guides} - excluded
    return {r["id"]:r["revision"] for r in rows if r["id"] in eligible
            and r["provenance"].get("timestamp_basis") == "received"
            and r["provenance"].get("channel") == info["channel"]}


def annotate_scene(db,info,record):
    result = record.copy()
    guides = omission_guides(db,info,record)
    if guides:
        result["guides"] = guides
        result["guide_revisions"] = stageable(db,info,guides)
    errors = detector_errors(db,info,record)
    if errors:
        result["errors"] = errors
    return result


def review_listing(store, offset, mode="all"):
    from zoneinfo import ZoneInfo

    if mode not in ("all","misses","drafts","omissions","errors","validation","hourly"):
        raise ValueError("Invalid still filter")
    with store.connect() as db:
        db.execute("BEGIN")
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        reviewed = "scene_reviews" in tables
        zone = ZoneInfo("America/Denver")

        def unreviewed(session):
            latest = reviewed and db.execute("""SELECT json_extract(record, '$.state') FROM scene_reviews
                WHERE session=? ORDER BY revision DESC LIMIT 1""",(session,)).fetchone()
            return not latest or latest[0] == "unreviewed"

        selected_hours = set()

        def validation(item):
            # Keep selection independent of detector success, score and predicted count.
            if "dataset_roles" not in tables:
                return False
            day = datetime.fromisoformat(item["received"]).astimezone(zone).date().isoformat()
            assigned = all(db.execute("""SELECT 1 FROM dataset_roles
                       WHERE kind=? AND identifier=? AND split='validation'""",pair).fetchone()
                       for pair in (("session",item["session"]),("day",day)))
            if not assigned:
                return False
            if mode == "hourly":
                # Listing visits newest first. Reserve the slot before checking
                # reviews so saving cannot promote another frame from that hour.
                hour = item["received"][:13]
                if hour in selected_hours:
                    return False
                selected_hours.add(hour)
            return unreviewed(item["session"])

        def needs_check(item):
            if not {"snapshot_runs","dataset_roles"} <= tables:
                return False
            day = datetime.fromisoformat(item["received"]).astimezone(zone).date().isoformat()
            session = item["session"]
            row = db.execute("""SELECT 1 FROM snapshot_runs r
                JOIN dataset_roles s ON s.kind='session' AND s.identifier=r.checksum AND s.split='train'
                JOIN dataset_roles d ON d.kind='day' AND d.identifier=? AND d.split='train'
                WHERE r.checksum=? AND json_extract(report,'$.received')=?
                  AND json_extract(report,'$.channel')=?
                  AND json_extract(report,'$.proposals')=0""",
                (day,session,item["received"],item["channel"])).fetchone()
            return row and unreviewed(session)

        targets = draft_targets(db, store.path.parent)

        def needs_review(item):
            if not drafts(db, store.path.parent, [item], targets):
                return False
            return not reviewed or not db.execute(
                "SELECT 1 FROM scene_reviews WHERE session=? LIMIT 1", (item["session"],)).fetchone()

        def flagged(item):
            row = reviewed and db.execute("SELECT record FROM scene_reviews WHERE session=? "
                                         "ORDER BY revision DESC LIMIT 1",(item["session"],)).fetchone()
            inspect = detector_errors if mode=="errors" else omission_guides
            return row and inspect(db,item,json.loads(row[0]))

        include = {"all": None, "misses": needs_check, "drafts": needs_review,"validation":validation, "hourly":validation,
                   "omissions":flagged, "errors":flagged}[mode]
        page = listing(store.path.parent, offset, include)
        page["mode"] = mode
        available = drafts(db, store.path.parent, page["items"], targets)
        for item in page["items"]:
            row = reviewed and db.execute("""SELECT json_extract(record, '$.state') FROM scene_reviews
                WHERE session=? ORDER BY revision DESC LIMIT 1""", (item["session"],)).fetchone()
            item["scene"] = row[0] if row else "unreviewed"
            item["draft"] = item["session"] in available and not row
    return page


def scene(store, filename, edit=None):
    """Save complete visible extents separately from identity crops and detector suggestions."""
    import shutil
    from PIL import Image

    if not SNAPSHOT.fullmatch(filename):
        raise FileNotFoundError
    root = store.path.parent
    path = root / "recordings" / "instar" / filename
    info = describe(path, cutoff(root))
    if not info:
        raise FileNotFoundError
    with path.open("rb") as source:
        raw = source.read(MAX_JPEG + 1)
    if len(raw) > MAX_JPEG or sha256(raw).hexdigest() != info["session"]:
        raise FileNotFoundError
    with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
        if image.width * image.height > 4_000_000:
            raise ValueError("Oversized image")
        size = image.size
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE" if edit is not None else "BEGIN")
        db.execute("""CREATE TABLE IF NOT EXISTS scene_reviews (
            session TEXT, revision INTEGER, record TEXT NOT NULL, PRIMARY KEY(session,revision))""")
        row = db.execute("SELECT record FROM scene_reviews WHERE session=? ORDER BY revision DESC LIMIT 1",
                         (info["session"],)).fetchone()
        current = json.loads(row[0]) if row else {"revision": 0, "boxes": [], "state": "unreviewed"}
        draft = None
        if not row and size == (1280,720):
            draft = drafts(db, root, [info]).get(info["session"])
        if edit is None:
            current = annotate_scene(db,info,current)
            return 200, current | ({"draft": draft} if draft else {})
        assisted = edit.get("assisted", False) if isinstance(edit, dict) else False
        if type(assisted) is not bool:
            raise ValueError("Invalid origin")
        if not isinstance(edit, dict) or set(edit) - {"assisted", "outlines"} != {"revision", "boxes", "state"} or type(edit["revision"]) is not int:
            raise ValueError("Invalid scene")
        if edit["revision"] != current["revision"]:
            return 409, {"error": "Scene changed. Reload before editing."}
        outlines = edit.get("outlines", {})
        if (not isinstance(outlines,dict) or len(outlines)>8
                or any(type(v) is not int for v in outlines.values())):
            raise ValueError("Invalid outline references")
        if assisted and not outlines and not draft and not current.get("assisted"):
            raise ValueError("No draft available")
        boxes = edit["boxes"]
        if (not isinstance(boxes, list) or len(boxes) > 8 or
                edit["state"] not in (("complete",) if boxes else ("empty", "unreviewed"))):
            raise ValueError("Invalid scene state")
        targets = []
        for rect in boxes:
            if (not isinstance(rect, list) or len(rect) != 4 or
                    any(type(n) is not int or not 0 <= n <= 10000 for n in rect)):
                raise ValueError("Invalid scene rectangle")
            box = [round(n * edge / 10000) for n, edge in zip(rect, size * 2)]
            if min(box[2]-box[0], box[3]-box[1]) < 12 or any(iou(box, old) >= .90 for old in targets):
                raise ValueError("Small or duplicate rectangle")
            targets.append(box)
        if outlines:
            guides = omission_guides(db, info, current)
            available = {g["id"]:g["box"] for g in guides}
            revisions = stageable(db,info,guides)
            used = []
            for key, revision in outlines.items():
                if revisions.get(key) != revision:
                    return 409, {"error":"Crop outline changed. Reload the scene before saving."}
                target = available[key]
                if target not in targets or any(iou(target, prior) >= .5 for prior in used):
                    raise ValueError("Invalid outline selection")
                used.append(target)
            assisted = True
        if shutil.disk_usage(root).free < store.config.get("reserve_bytes", DEFAULT_RESERVE) + 65536:
            raise ValueError("Crop collection storage limit reached")
        record = {**edit, "assisted": assisted or current.get("assisted", False), "source": info["session"], "received": info["received"], "frame_size": list(size),
                  "targets": targets, "revision": current["revision"]+1,
                  "kind": "operator scene review", "updated": datetime.now(UTC).isoformat()}
        db.execute("INSERT INTO scene_reviews VALUES (?,?,?)",
                   (info["session"], record["revision"], json.dumps(record)))
        return 200, annotate_scene(db,info,record)
