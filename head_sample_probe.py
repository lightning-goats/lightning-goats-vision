"""Count eligible anchors for the numeric fit. No fitting or sample persistence."""
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from dashboard import ROOT
from detection import create_session, MEGADETECTOR, prepare
from detector_dataset import labels
from detector_features import instrument
from fit_guard import healthy, public_stats
from goat_head import sample, RECIPE
from gpu_trace import trace_summary
from profile_trial import available
from raw_proposals import verify
from recognition import digest
from snapshot_review import SnapshotGuard
from tone_audit import cohort


def run(db):
    guard = SnapshotGuard()

    def check():
        available()
        guard()
        available()
        if not healthy(public_stats(ROOT/"local/obs-counters.json")):
            raise RuntimeError("OBS unavailable or degraded")

    check()
    records = cohort(db)
    graph, heads = instrument((ROOT/"local/models/mdv6.onnx").read_bytes())
    rng = np.random.default_rng(RECIPE["seed"])
    frames = []
    with TemporaryDirectory() as folder:
        check()
        session = create_session(graph, "cuda", Path(folder)/"trace")
        for row in records:
            image, _ = verify(db, row)
            tensor, padding = prepare(image)
            check()
            outputs = session.run(None, {"images":tensor})
            if not frames:
                trace = trace_summary(json.loads(Path(session.end_profiling()).read_text()))
            batch = sample(outputs, heads, padding, labels(row["targets"],row["frame_size"]), rng)
            counts = [dict(positive=int(y.sum()), negative=len(y)-int(y.sum()),
                           bytes=x.nbytes+y.nbytes) for x,y in batch]
            frames.append(dict(source=row["source"], levels=counts, targets=len(row["targets"])))
        del session
    check()
    if records != cohort(db):
        raise ValueError("Changed reviews")
    return dict(timestamp=datetime.now(UTC).isoformat(), annotation=digest(records),
                detector=MEGADETECTOR, graph=sha256(graph).hexdigest(), recipe=RECIPE,
                trace=trace, frames=frames)


if __name__ == "__main__":
    path = ROOT/json.loads((ROOT/"config.json").read_text())["database"]
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        print(json.dumps(run(db)))
