"""Bound private recognition diagnostics independently of the queued fit worker."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile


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


def cached_matrix(raw, count, expected):
    import numpy as np
    # Three 16-bin RGB bands plus six 81-bin texture histograms.
    width = 3*3*16 + 6*81
    if (not 1<=count<=320 or len(raw)!=count*width*8 or sha256(raw).hexdigest()!=expected):
        raise ValueError("Training features changed")
    result = np.frombuffer(raw,dtype=np.float64).reshape(count,width)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite gallery")
    return result


def save_gallery(path, raw, count, expected):
    """Publish only complete matrices matching the screened training report."""
    cached_matrix(raw,count,expected)
    with NamedTemporaryFile(dir=path.parent,delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(raw)
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
