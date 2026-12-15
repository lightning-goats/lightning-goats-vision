"""Compute reviewed snapshot deadlines without copying pixels or exposing labels."""

from contextlib import closing
from datetime import datetime, UTC
import json
import sqlite3
import time

from snapshot_archive import SNAPSHOT, MAX_JPEG

REVIEW_DAYS = 30
REVIEW_BYTES = 128 * 1024**2


def enabled(root):
    path = root/"scene-retention.json"
    if not path.exists():
        return False
    policy = json.loads(path.read_text())
    if policy != {"reviewed_days": REVIEW_DAYS, "reviewed_bytes": REVIEW_BYTES}:
        raise ValueError("Invalid reviewed snapshot policy")
    return True


def reviewed(database):
    if not database.exists():
        return set()
    with closing(sqlite3.connect(database.resolve().as_uri()+"?mode=ro", uri=True, timeout=2)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scene_reviews'").fetchone():
            return set()
        rows = db.execute("""SELECT session, json_extract(record,'$.received')
            FROM scene_reviews JOIN (
                SELECT session,MAX(revision) AS revision FROM scene_reviews GROUP BY session
            ) USING(session,revision)
            WHERE json_extract(record,'$.source')=session
              AND json_extract(record,'$.kind')='operator scene review'
              AND json_extract(record,'$.state') IN ('complete','empty')""")
        return set(rows)


def inventory(folder, database, days, *, now=None, expire=None):
    """Newest reviewed receipts get first claim within the existing snapshot budget."""
    if type(days) is not int or days < 1:
        raise ValueError("Invalid snapshot age")
    now = time.time() if now is None else now
    extend = enabled(database.parent)
    if extend and (days != 7 or not database.is_file()):
        raise ValueError("Reviewed retention requires the review database and seven-day base policy")
    active = reviewed(database)
    keep = set()
    count = used = extended = overflow = soon = 0
    first = None
    for path in sorted(folder.glob("instar-*.jpg"), reverse=True):
        match = SNAPSHOT.fullmatch(path.name)
        if not match or path.is_symlink() or not path.is_file():
            continue
        stamp, _, session = match.groups()
        received = datetime.strptime(stamp,"%Y%m%dT%H%M%S%fZ").replace(tzinfo=UTC)
        if (session, received.isoformat()) not in active:
            continue
        size = path.stat().st_size
        age = now - received.timestamp()
        if not 0 < size <= MAX_JPEG or age < 0:
            continue
        if age >= (REVIEW_DAYS if extend else days)*86400:
            if extend and expire is not None:
                expire.add(path.name)
            continue
        deadline = received.timestamp() + days*86400
        if extend and extended + size <= REVIEW_BYTES:
            keep.add(path.name)
            extended += size
            deadline = received.timestamp() + REVIEW_DAYS*86400
        elif extend:
            overflow += 1
            if expire is not None:
                expire.add(path.name)
            continue
        if deadline < now:
            continue
        first = min(first,deadline) if first is not None else deadline
        soon += deadline-now <= 2*86400
        used += size
        count += 1
    return keep, dict(reviewed_count=count, reviewed_bytes=used, reviewed_soon=soon,
                      reviewed_days=REVIEW_DAYS if extend else days, extended_count=len(keep),
                      extended_bytes=extended, extended_cap=REVIEW_BYTES if extend else 0,
                      reviewed_overflow=overflow, earliest_expiry=int(first or 0))
