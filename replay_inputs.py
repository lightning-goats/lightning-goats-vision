"""Bound private recognition diagnostics independently of the queued fit worker."""
from hashlib import sha256


def check_budget(training, queries):
    # Preserve smaller existing replays with a large fraction of validation rows.
    if training > 320 or (training + queries > 256 and queries > 96):
        raise ValueError("Replay exceeds training or query budget")


def read_crops(store, rows, check):
    """Reuse a connection without holding a cursor or read transaction across work."""
    if any(r["split"] not in ("train", "validation") for r in rows):
        raise ValueError("Final evaluation inputs are reserved")
    training = sum(r["split"] == "train" for r in rows)
    check_budget(training, len(rows) - training)
    with store.connect() as db:
        for start in range(0, len(rows), 8):
            check()
            batch = rows[start:start+8]
            keys = [r["id"] for r in batch]
            marks = ",".join("?" for _ in keys)
            found = dict(db.execute(f"SELECT id,image FROM crops WHERE id IN ({marks})", keys))
            for row in batch:
                raw = found.get(row["id"])
                if not raw or sha256(raw).hexdigest() != row["id"]:
                    raise ValueError("Missing or changed replay crop")
                yield row,raw
