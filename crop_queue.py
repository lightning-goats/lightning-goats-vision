"""Local crop storage and revision history for the operator review queue."""

from collections import defaultdict
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo
from hashlib import sha256
import json
import shutil
import struct
from uuid import uuid4

from regions import iou
from recognition import digest, SPLITS


MAX_IMAGE = 256 * 1024
MAX_EDGE = 512
MAX_CONTEXT = 768 * 1024
DEFAULT_QUOTA = 256 * 1024**2
DEFAULT_RESERVE = 10 * 1024**3
CONDITIONS = ("near", "far", "side", "front", "shadow", "group", "partial", "feeding", "resting", "mesh")
SCHEMA = """
CREATE TABLE IF NOT EXISTS crops (
    id TEXT PRIMARY KEY, image BLOB NOT NULL, provenance TEXT NOT NULL,
    label TEXT, revision INTEGER NOT NULL DEFAULT 0, updated TEXT
);
CREATE TABLE IF NOT EXISTS crop_events (
    crop_id TEXT NOT NULL, revision INTEGER NOT NULL, label TEXT, updated TEXT NOT NULL,
    PRIMARY KEY (crop_id, revision)
);
CREATE TABLE IF NOT EXISTS visual_suggestions (
    crop_id TEXT PRIMARY KEY REFERENCES crops(id) ON DELETE CASCADE,
    name TEXT NOT NULL, cue TEXT NOT NULL, updated TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS remove_visual_suggestion AFTER DELETE ON crops
BEGIN
    DELETE FROM visual_suggestions WHERE crop_id=OLD.id;
END;
CREATE TABLE IF NOT EXISTS masked_votes (
    crop_id TEXT PRIMARY KEY, batch TEXT NOT NULL, day TEXT NOT NULL,
    name TEXT, updated TEXT NOT NULL, expired INTEGER NOT NULL DEFAULT 0
);
CREATE TRIGGER IF NOT EXISTS expire_masked_vote AFTER DELETE ON crops
BEGIN
    UPDATE masked_votes SET expired=1 WHERE crop_id=OLD.id;
END;
CREATE TRIGGER IF NOT EXISTS prevent_hint BEFORE INSERT ON visual_suggestions
WHEN EXISTS(SELECT 1 FROM masked_votes WHERE crop_id=NEW.crop_id AND expired=0)
BEGIN
    SELECT RAISE(ABORT, 'Independent review pending');
END;
CREATE TABLE IF NOT EXISTS crop_context (
    crop_id TEXT PRIMARY KEY REFERENCES crops(id), image BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS segment_starts (
    crop_id TEXT PRIMARY KEY REFERENCES crops(id), updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_edits (
    crop_id TEXT, revision INTEGER, batch_id TEXT NOT NULL,
    PRIMARY KEY(crop_id, revision)
);
CREATE TABLE IF NOT EXISTS duplicate_events (
    event INTEGER PRIMARY KEY, pair TEXT NOT NULL, first_id TEXT NOT NULL,
    second_id TEXT NOT NULL, chosen TEXT, updated TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS duplicate_history ON duplicate_events(pair,event);
CREATE INDEX IF NOT EXISTS by_track ON crops (
    json_extract(provenance, '$.source'), json_extract(provenance, '$.session'),
    json_extract(provenance, '$.track')
);
"""


def review_fields(row):
    item = dict(row)
    item["provenance"] = json.loads(item["provenance"])
    return item


def assignments(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='dataset_roles'").fetchone():
        return {}
    return {(kind,key):split for kind,key,split in db.execute(
        "SELECT kind,identifier,split FROM dataset_roles")}


def recording_role(item, roles, timezone="America/Denver"):
    """Match the Denver export calendar. Never infer a role from a day alone."""
    meta = item["provenance"]
    if meta["source"] != "approved-recording":
        return None, None
    day = datetime.fromisoformat(meta["captured_utc"]).astimezone(ZoneInfo(timezone)).date().isoformat()
    session = meta["session"]
    split = roles.get(("session",session))
    group = meta.get("related_group", digest([session,meta["track"]]))
    if (split not in SPLITS or roles.get(("day",day)) != split or
            roles.get(("id",item["id"]),split) != split or not isinstance(group,str) or
            roles.get(("related_group",group),split) != split):
        return "unassigned", day
    return split, day


def same_target(a, b):
    """Require a tightly overlapping manual and detector box in the same image."""
    if {a.get("origin"), b.get("origin")} != {"instar-manual", "instar-snapshot"}:
        return False
    if a.get("proposal") or b.get("proposal") or not a.get("frame_size") or a["frame_size"] != b.get("frame_size"):
        return False
    boxes = [a.get("box"), b.get("box")]
    if any(not isinstance(box, (tuple,list)) or len(box) != 4 or
           not all(type(x) is int for x in box) or box[0] >= box[2] or box[1] >= box[3] for box in boxes):
        return False
    left, right = boxes
    area = min((x2-x1)*(y2-y1) for x1,y1,x2,y2 in boxes)
    overlap = max(0,min(left[2],right[2])-max(left[0],right[0])) * max(0,min(left[3],right[3])-max(left[1],right[1]))
    return overlap >= .90*area and iou(left,right) >= .60


def scene_pair(db, first, second):
    """Resolve a hand selection repeated via one current, unambiguous saved scene box."""
    if db is None or not all(m.get("origin") == "instar-manual" for m in (first, second)):
        return False
    if ("scene_revision" in first) == ("scene_revision" in second):
        return False
    saved, free = (first,second) if "scene_revision" in first else (second,first)
    if (not db.execute("SELECT 1 FROM sqlite_master WHERE name='scene_reviews'").fetchone()
            or saved.get("channel") != free.get("channel") or saved.get("channel") is None):
        return False
    row = db.execute("SELECT record FROM scene_reviews WHERE session=? ORDER BY revision DESC LIMIT 1",
                     (saved["session"],)).fetchone()
    if not row:
        return False
    scene = json.loads(row[0])
    number = saved.get("scene_number")
    if (scene.get("state") != "complete" or scene.get("kind") != "operator scene review"
            or scene.get("source") != saved["session"] or scene.get("revision") != saved["scene_revision"]
            or scene.get("received") != saved["captured_utc"] or type(number) is not int
            or not 1 <= number <= len(scene["targets"]) or saved.get("box") != scene["targets"][number-1]
            or scene.get("frame_size") != saved.get("frame_size") or saved.get("frame_size") != free.get("frame_size")):
        return False
    box = free.get("box")
    if not box or iou(box,saved["box"]) < .75:
        return False
    a,b,c,d = saved["box"]
    x,y,r,s = box
    return (a <= x < r <= c and b <= y < s <= d and
            all(i == number or iou(other,box) < .10
                for i,other in enumerate(scene["targets"],1)))


def pair_state(db, group):
    """Only allow a deliberate choice between overlapping same-name camera crops."""
    if db is None or len(group)!=2 or not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='duplicate_events'").fetchone():
        return None
    first,second = sorted(group,key=lambda item:item["id"])
    a,b = first["provenance"],second["provenance"]
    if (any(m.get("origin") not in ("instar-manual","instar-snapshot") or
            m.get("timestamp_basis")!="received" or not m.get("box") for m in (a,b))
            or a.get("channel") not in (11,12,13) or a["channel"]!=b.get("channel")
            or not a.get("frame_size") or a["frame_size"]!=b.get("frame_size")
            or iou(a["box"],b["box"])<=0):
        return None
    key = digest([(r["id"],r["label"],r["revision"]) for r in (first,second)])
    row = db.execute("SELECT event,chosen FROM duplicate_events WHERE pair=? ORDER BY event DESC LIMIT 1",
                     (key,)).fetchone()
    return dict(pair=key,version=digest([key,row[0] if row else 0]),chosen=row[1] if row else None)


def review_groups(samples, labels, db=None, decisions=None):
    """Separate duplicate views from incompatible claims. Preserve every stored edit."""
    frames = {}
    for item in samples:
        meta, name = item["provenance"], item["label"]
        if (meta["source"] != "approved-recording" or name not in labels
                or name in ("Unknown", "Not a goat", "Defer")):
            continue
        key = meta["session"], datetime.fromisoformat(meta["captured_utc"]).isoformat()
        frames.setdefault(key, []).append(item)
    conflicts, duplicates = [], {}
    for (_, timestamp), items in frames.items():
        if len(items) < 2:
            continue
        by_name = {}
        ambiguous = set()
        for index, item in enumerate(items):
            by_name.setdefault(item["label"], []).append(item)
            for other in items[:index]:
                if item["label"] != other["label"] and (
                        same_target(item["provenance"], other["provenance"]) or
                        scene_pair(db,item["provenance"],other["provenance"])):
                    ids = [item["id"], other["id"]]
                    ambiguous.update(ids)
                    conflicts.append({"label":item["label"]+" / "+other["label"],
                                      "captured_utc":timestamp,"ids":ids})
        for name, group in by_name.items():
            if len(group) < 2:
                continue
            ids = [item["id"] for item in group]
            if (len(group) == 2 and not ambiguous.intersection(ids) and
                    scene_pair(db,group[0]["provenance"],group[1]["provenance"])):
                free,saved = sorted(group,key=lambda item:"scene_revision" in item["provenance"])
                duplicates[free["id"]] = saved["id"]
            elif (len(group) == 2 and not ambiguous.intersection(ids) and
                    same_target(group[0]["provenance"], group[1]["provenance"])):
                manual, auto = sorted(group,key=lambda item:item["provenance"]["origin"])
                duplicates[auto["id"]] = manual["id"]
            else:
                conflict = {"label":name,"captured_utc":timestamp,"ids":ids}
                state = None if ambiguous.intersection(ids) else pair_state(db,group)
                if state:
                    conflict.update(state)
                    if decisions is not None:
                        decisions.append(conflict)
                    if state["chosen"] in ids:
                        duplicates[next(key for key in ids if key!=state["chosen"])] = state["chosen"]
                        continue
                conflicts.append(conflict)
    return conflicts, duplicates


def training_reviews(db, names, timezone="America/Denver"):
    """Fingerprint eligible training reviews without opening any crop or context image."""
    roles = assignments(db)
    if not roles:
        return None
    items = [review_fields(row) for row in db.execute("""
        SELECT id, label, revision, provenance FROM crops JOIN dataset_roles
        ON kind='session' AND split='train' AND identifier=json_extract(provenance,'$.session')
        WHERE label IS NOT NULL AND label<>'Defer'
          AND json_extract(provenance,'$.source')='approved-recording' ORDER BY id""")]
    conflicts,duplicates = review_groups(items,names,db)
    excluded = set(duplicates) | {key for group in conflicts for key in group["ids"]}
    return digest([(item["id"],item["revision"],item["label"],item["provenance"]["session"],
                    item["provenance"]["captured_utc"],item["provenance"]["track"])
                   for item in items if item["id"] not in excluded
                   and recording_role(item,roles,timezone)[0]=="train"])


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


def record_edit(db, item, label, updated, undo):
    crop_id, revision = item["id"], item["revision"]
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
    db.execute("INSERT INTO crop_events VALUES (?, ?, ?, ?)", (crop_id, revision, label, updated))
    return item | {"label": label, "revision": revision, "updated": updated}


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
            # Manual and automatic proposals on the same JPEG can describe the same goat.
            if provenance.get("origin") in ("instar-snapshot", "instar-manual") and "box" in provenance:
                for item in db.execute("""
                    SELECT id, provenance FROM crops
                    WHERE json_extract(provenance, '$.source') = ?
                      AND json_extract(provenance, '$.session') = ?
                      AND json_extract(provenance, '$.origin') IN ('instar-snapshot', 'instar-manual')
                """, (provenance["source"], provenance["session"])):
                    other = json.loads(item["provenance"]).get("box")
                    if other and iou(other, provenance["box"]) >= 0.85:
                        return item["id"], False
            extra = len(image) + len(context or b"")
            free = shutil.disk_usage(self.path.parent).free
            if payload_bytes(db) + extra > quota or free < reserve + extra + MAX_IMAGE:
                raise ValueError("Crop collection storage limit reached")
            db.execute("INSERT INTO crops (id, image, provenance) VALUES (?, ?, ?)",
                       (crop_id, image, metadata))
            if context is not None:
                db.execute("INSERT INTO crop_context VALUES (?, ?)", (crop_id, context))
        return crop_id, True

    @staticmethod
    def priority_page(db, filters, values, offset, *, variety="original"):
        """Balance training receipts across recording days, positions and hours."""
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='dataset_roles'").fetchone():
            return []
        roles = assignments(db)
        zone = ZoneInfo("America/Denver")
        days, views, hours = defaultdict(set), defaultdict(set), defaultdict(set)
        if variety not in ("original", "rotate", "rare", "overlap", "balanced"):
            raise ValueError("Unknown priority method")
        reviewed = defaultdict(int)
        recent = defaultdict(list)
        seen_views = defaultdict(set)
        bins = {}
        pending = []
        rows = db.execute("""
            SELECT id, provenance, label, revision, updated, (""" + " AND ".join(filters) + """) AS eligible
            FROM crops JOIN dataset_roles ON kind='session' AND split='train'
              AND identifier=json_extract(provenance,'$.session')
            WHERE json_extract(provenance,'$.source')='approved-recording'
              AND json_extract(provenance,'$.origin') IN ('instar-manual','instar-snapshot')
            """, values)
        for row in rows:
            item = review_fields(row)
            meta = item["provenance"]
            stamp = datetime.fromisoformat(meta["captured_utc"]).astimezone(zone)
            if recording_role(item,roles)[0] != "train" or meta.get("timestamp_basis") != "received":
                continue
            frame,box = meta.get("frame_size"),meta.get("box")
            if not (isinstance(frame,list) and len(frame)==2 and isinstance(box,list) and len(box)==4
                    and all(type(n) is int for n in frame+box) and 0 <= box[0] < box[2] <= frame[0]
                    and 0 <= box[1] < box[3] <= frame[1]):
                continue
            third = ("left","middle","right")[(3*(box[0]+box[2]))//(2*frame[0])]
            camera = (meta.get("channel"),*frame)
            day = (camera,stamp.date().isoformat())
            region = (camera,third)
            hour = (camera,stamp.hour)
            if variety in ("rotate","rare"):
                aspect = (box[2]-box[0])/(box[3]-box[1])
                cell = (camera, 4*(box[0]+box[2])//frame[0], 2*(box[1]+box[3])//frame[1],
                        "wide" if aspect>1.25 else "tall" if aspect<.8 else "square")
                bins[item["id"]] = cell
                if item["label"] not in (None,"Defer"):
                    seen_views[cell].add(meta["session"])
            if item["label"] not in (None,"Defer"):
                if variety in ("overlap", "balanced"):
                    recent[day].append((stamp.timestamp(), box))
                reviewed[meta["session"]] += 1
                days[day].add(meta["session"])
                views[region].add(meta["session"])
                hours[hour].add(meta["session"])
            elif item.pop("eligible"):
                pending.append((item,day,region,hour))
        def rank(entry):
            item,day,region,hour = entry
            return (item["label"] is not None,len(days[day]),len(views[region]),len(hours[hour]),
                    item["provenance"].get("score") or 0,item["provenance"]["captured_utc"],item["id"])
        # Take one fresh crop per receipt before repeats, then handle deferrals.
        repeats = defaultdict(int)
        ranked = []
        for entry in sorted(pending,key=rank):
            item,day,region,hour = entry
            deferred = item["label"] is not None
            receipt = deferred,item["provenance"]["session"]
            prior = reviewed[receipt[1]] if variety == "balanced" else 0
            ranked.append(((deferred,prior+repeats[receipt],len(days[day])),entry))
            repeats[receipt] += 1
        # Within each tier rotate hours inside thirds, thirds inside days,
        # then days with equal support. Stable sorts preserve earlier ties.
        for depth in (3,2,1):
            seen = defaultdict(int)
            def round_number(pair):
                tier,entry = pair
                bucket = tier,entry[1:depth+1]
                seen[bucket] += 1
                return tier,seen[bucket]
            ranked.sort(key=round_number)
        if variety in ("rotate","rare"):
            # Rotate within the same fresh/deferred, receipt and day support tiers.
            turns = defaultdict(int)
            def exposure(pair):
                tier,entry = pair
                cell = bins[entry[0]["id"]]
                turn = turns[tier,cell]
                turns[tier,cell] += 1
                return tier,turn,len(seen_views[cell]) if variety == "rare" else 0
            ranked.sort(key=exposure)
        if variety in ("overlap", "balanced"):
            for group in recent.values():
                group.sort()
            # Do not let later proposals or deferrals displace earlier receipt tiers.
            def likely_repeat(pair):
                tier,(item,day,region,hour) = pair
                meta = item["provenance"]
                seconds = datetime.fromisoformat(meta["captured_utc"]).timestamp()
                prior = recent[day]
                repeat = any(abs(seconds-t) < 3600 and iou(meta["box"],box) >= .8
                             for t,box in prior[-128:])
                if not repeat:
                    prior.append((seconds,meta["box"]))
                return tier,repeat
            ranked.sort(key=likely_repeat)
        page = []
        for _,(item,day,region,hour) in ranked[offset:offset+50]:
            item["priority"] = {"reviewed_here":reviewed[item["provenance"]["session"]],
                                "day":day[1],"day_receipts":len(days[day]),
                                "third":region[1],"receipts":len(views[region]),
                                "hour":hour[1],"hour_receipts":len(hours[hour])}
            page.append(item)
        return page

    def page(self, status=None, offset=0, identity=None, source=None, score=None, split=None):
        predicates = {None: "1", "priority": "label IS NULL OR label = 'Defer'", "pending": "label IS NULL OR label = 'Defer'",
                      "reviewed": "label IS NOT NULL AND label <> 'Defer'"}
        if status not in predicates or not 0 <= offset <= 1_000_000:
            raise ValueError("Invalid queue filter")
        if identity is not None and identity not in self.labels:
            raise ValueError("Invalid identity")
        if source not in (None, "approved-recording", "synthetic"):
            raise ValueError("Invalid crop source")
        if split not in (None, *SPLITS, "unassigned"):
            raise ValueError("Invalid recording split")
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
            if status == "priority":
                return self.priority_page(db,filters,values,offset,variety="balanced") if split in (None,"train") else []
            if split:
                db.execute("BEGIN")
                roles = assignments(db)
                rows = db.execute("SELECT id, provenance, label, revision, updated FROM crops WHERE "
                                  + " AND ".join(filters) + " ORDER BY label IS NOT NULL, rowid", values)
                from itertools import islice
                matches = (item for item in map(review_fields,rows) if recording_role(item,roles)[0] == split)
                return list(islice(matches,offset,offset+50))
            return [review_fields(row) for row in db.execute(
                "SELECT id, provenance, label, revision, updated FROM crops WHERE "
                + " AND ".join(filters) +
                " ORDER BY json_extract(provenance, '$.source'), label IS NOT NULL, rowid LIMIT 50 OFFSET ?",
                [*values, offset])]

    def suggest(self, crop_id, name, cue):
        """Local assistant notes only. Never update label events or the dataset."""
        from recognition import NAMES
        if name not in NAMES or not isinstance(cue,str) or not 1<=len(cue.strip())<=240:
            raise ValueError("Expected a name and short visual cue")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT id, provenance FROM crops WHERE id=? AND revision=0 AND label IS NULL",
                             (crop_id,)).fetchone()
            if not row or recording_role(review_fields(row),assignments(db))[0]!="train":
                raise ValueError("Need a fresh training crop")
            if db.execute("SELECT 1 FROM masked_votes WHERE crop_id=? AND expired=0",(crop_id,)).fetchone():
                raise ValueError("Independent review pending")
            db.execute("INSERT OR REPLACE INTO visual_suggestions VALUES (?,?,?,?)",
                       (crop_id,name,cue.strip(),datetime.now(UTC).isoformat()))

    def review(self, crop_id):
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT id, provenance, label, revision, updated, "
                             "EXISTS(SELECT 1 FROM crop_context WHERE crop_id = crops.id) AS has_context "
                             "FROM crops WHERE id = ?",
                             (crop_id,)).fetchone()
            if not row:
                return None
            history = [dict(event) for event in db.execute(
                "SELECT revision, label, updated FROM crop_events WHERE crop_id = ? "
                "ORDER BY revision DESC LIMIT 10", (crop_id,))]
            item = review_fields(row)
            if db.execute("SELECT 1 FROM duplicate_events WHERE first_id=? OR second_id=? LIMIT 1",
                          (crop_id,crop_id)).fetchone():
                options = self.frame_choices(db,crop_id)
                item["confirmed_pair"] = next((p for p in options if p["chosen"] and crop_id in p["ids"]),None)
            role,day = recording_role(item,assignments(db))
            if role=="train" and item["revision"]==0 and item["label"] is None:
                hint = db.execute("SELECT name,cue,updated FROM visual_suggestions WHERE crop_id=?",
                                  (crop_id,)).fetchone()
                if hint:
                    item["visual_suggestion"] = dict(hint)
            return item | {"history": history, "split": role, "recording_day": day}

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
        support = {key:dict(pending=0,named=dict.fromkeys(names,0),unknown=0,negative=0)
                   for key in (*SPLITS,"unassigned")}
        with self.connect() as db:
            db.execute("BEGIN")
            roles = assignments(db)
            used = payload_bytes(db)
            items = [review_fields(row) for row in db.execute("SELECT id, label, revision, provenance FROM crops")]
            decisions = []
            conflicts, duplicates = review_groups(items, names, db,decisions)
            held = {key for group in conflicts for key in group["ids"]}
            from masked_review import tally
            masked = tally(db,items,roles,held.union(duplicates))
            for row in items:
                meta = row["provenance"]
                if meta["source"] != "approved-recording":
                    synthetic += 1
                    continue
                recorded += 1
                split,day = recording_role(row,roles)
                group = support[split]
                name = row["label"]
                if name in (None, "Defer"):
                    pending += 1
                    group["pending"] += 1
                elif name == "Unknown":
                    group["unknown"] += 1
                elif name == "Not a goat":
                    group["negative"] += 1
                if name in counts and row["id"] not in held and row["id"] not in duplicates:
                    counts[name] += 1
                    group["named"][name] += 1
                    days[name].add(day)
                    missing[name].difference_update(meta.get("conditions", []))
        free = shutil.disk_usage(self.path.parent).free
        goats = {name: {"verified": counts[name], "days": len(days[name]),
                        "missing_conditions": sorted(missing[name])} for name in names}
        return {"goats": goats, "masked_review": masked, "splits": support, "initial_target": 200, "recorded": recorded,
                "confirmed_pairs":[p for p in decisions if p["chosen"]][-12:],
                "conflicts": conflicts[:12], "held": len(held), "duplicates": len(duplicates),
                "pending": pending, "synthetic": synthetic, "used_bytes": used,
                "quota_bytes": quota, "free_bytes": free, "reserve_bytes": reserve}

    def frame_choices(self,db,crop_id):
        items = [review_fields(row) for row in db.execute("""
            SELECT id,label,revision,provenance FROM crops WHERE
            json_extract(provenance,'$.source')='approved-recording' AND
            json_extract(provenance,'$.session')=(SELECT json_extract(provenance,'$.session')
                FROM crops WHERE id=?)""",(crop_id,))]
        options = []
        review_groups(items,self.labels,db,options)
        return options

    def choose_duplicate(self, data, updated):
        if (set(data)!={"ids","version","chosen"} or not isinstance(data["ids"],list)
                or len(data["ids"])!=2 or not all(isinstance(k,str) for k in data["ids"])
                or data["chosen"] not in [None,*data["ids"]]):
            raise ValueError("Invalid pair")
        ids = sorted(data["ids"])
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for state in self.frame_choices(db,ids[0]):
                if (sorted(state["ids"])!=ids or state["version"]!=data["version"]
                        or bool(state["chosen"])==bool(data["chosen"])):
                    continue
                db.execute("""INSERT INTO duplicate_events(pair,first_id,second_id,chosen,updated)
                              VALUES (?,?,?,?,?)""",(state["pair"],*ids,data["chosen"],updated))
                return 200,{"chosen":data["chosen"]}
            return 409,{"error":"Pair changed. Reload before choosing."}

    def expire_camera_crops(self, days=7):
        """Recycle SQLite pages for unattended proposals that never received a review."""
        if type(days) is not int or days < 1:
            raise ValueError("Capture retention must be at least one day")
        cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("""
                SELECT id FROM crops WHERE revision=0 AND label IS NULL
                  AND json_extract(provenance, '$.origin')='instar-snapshot'
                  AND julianday(json_extract(provenance, '$.queued_utc')) < julianday(?)
                  AND NOT EXISTS(SELECT 1 FROM crop_events WHERE crop_id=crops.id)
                  AND NOT EXISTS(SELECT 1 FROM segment_starts WHERE crop_id=crops.id)
                LIMIT 16
            """, (cutoff,)).fetchall()
            db.executemany("DELETE FROM crop_context WHERE crop_id=?", rows)
            db.executemany("DELETE FROM crops WHERE id=?", rows)
        return len(rows)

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
            return 200, record_edit(db, item, label, updated, undo)

    @staticmethod
    def _segment(db, crop_id):
        anchor = db.execute("SELECT provenance FROM crops WHERE id=?", (crop_id,)).fetchone()
        if anchor is None:
            return None
        meta = json.loads(anchor["provenance"])
        rows = db.execute("""
            SELECT c.id, c.revision, c.label, json_extract(c.provenance, '$.captured_utc') AS captured,
                   s.crop_id IS NOT NULL AS boundary, b.batch_id
            FROM crops c LEFT JOIN segment_starts s ON c.id=s.crop_id
            LEFT JOIN batch_edits b ON b.crop_id=c.id AND b.revision=c.revision
            WHERE json_extract(c.provenance, '$.source') = ?
              AND json_extract(c.provenance, '$.session') = ?
              AND json_extract(c.provenance, '$.track') = ?
              AND json_extract(c.provenance, '$.series') IS ?
            ORDER BY julianday(captured), c.id
        """, (meta["source"], meta["session"], meta["track"], meta.get("series")))
        members = []
        found = False
        for row in rows:
            if row["boundary"]:
                if found:
                    break
                members.clear()
            if row["id"] == crop_id:
                found = True
            members.append(dict(row))
        signature = sha256(json.dumps(members, sort_keys=True).encode()).hexdigest()
        labels = {item["label"] for item in members if item["label"] not in (None, "Defer")}
        batches = {item.pop("batch_id") for item in members}
        undo = None not in batches and len(batches) == 1
        index = next(i for i, item in enumerate(members) if item["id"] == crop_id)
        start = max(0, min(index - 7, len(members) - 16))
        return {"members": members[start:start + 16], "total": len(members),
                "start": start, "version": signature, "mixed": len(labels) > 1,
                "can_undo": undo, "can_split": index > 0}

    def segment(self, crop_id):
        with self.connect() as db:
            db.execute("BEGIN")
            return self._segment(db, crop_id)

    def change_segment(self, crop_id, data, updated):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            segment = self._segment(db, crop_id)
            if not segment:
                return 404, {"error": "Crop unavailable"}
            if segment["version"] != data["version"]:
                return 409, segment
            action = data["action"]
            if action == "split" and segment["can_split"]:
                db.execute("INSERT INTO segment_starts VALUES (?, ?)", (crop_id, updated))
            else:
                if not 2 <= segment["total"] <= 16:
                    raise ValueError("Review all members in a smaller segment")
                undo = action == "undo" and segment["can_undo"]
                label = data.get("label")
                if not undo and (action != "label" or segment["mixed"] or label not in self.labels):
                    raise ValueError("Invalid segment edit")
                batch_id = uuid4().hex
                for item in segment["members"]:
                    changed = record_edit(db, item, label, updated, undo)
                    db.execute("INSERT INTO batch_edits VALUES (?, ?, ?)",
                               (item["id"], changed["revision"], batch_id))
            return 200, self._segment(db, crop_id)

    def export(self):
        with self.connect() as db:
            db.execute("BEGIN")
            samples = self.export_samples(db)
        manifest = {"schema": 1, "samples": samples}
        return manifest | {"dataset_version": sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()}

    def export_samples(self, db):
        """Resolve eligibility inside a single database snapshot, including recovery copies."""
        samples = [review_fields(row) for row in db.execute(
            "SELECT id, provenance, label, revision, updated FROM crops "
            "WHERE label IS NOT NULL AND label <> 'Defer' ORDER BY id")]
        conflicts, duplicates = review_groups(samples, self.labels, db)
        held = {key for group in conflicts for key in group["ids"]}
        for sample in samples:
            sample["training_eligible"] = (sample["provenance"]["source"] == "approved-recording"
                                           and sample["id"] not in held and sample["id"] not in duplicates)
            if sample["id"] in duplicates:
                sample["duplicate_of"] = duplicates[sample["id"]]
                sample["withheld_reason"] = "Duplicate of another reviewed crop"
            if sample["id"] in held:
                sample["withheld_reason"] = "Conflicting identity on the same frame"
        return samples
