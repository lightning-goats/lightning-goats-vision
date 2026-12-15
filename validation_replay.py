"""Replay one reviewed training image to check the offline scorer against a CUDA import."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import time

from dashboard import Store, ROOT
from detection import create_session, prepare
from detector_dataset import latest, labels
from goat_head import validation_frame
from gpu_trace import trace_summary
from profile_trial import available
from raw_proposals import verify
from snapshot_review import SnapshotGuard


def run(store,prefix):
    if len(prefix)<8 or any(c not in "0123456789abcdef" for c in prefix):
        raise ValueError("Expected a training receipt prefix")
    with store.connect() as db:
        db.execute("BEGIN")
        record, = [json.loads(raw) for key,raw,role in latest(db)
                   if role=="train" and key.startswith(prefix)]
        if record["state"]!="complete" or record["kind"]!="operator scene review":
            raise ValueError("Expected completed training review")
        image,saved = verify(db,record)
    guard = SnapshotGuard()
    calls = []
    def check():
        available()
        guard()
        available()
    with TemporaryDirectory() as folder:
        weights = (ROOT/"local/models/mdv6.onnx").read_bytes()
        from hashlib import sha256
        if sha256(weights).hexdigest()!=saved["detector"]:
            raise ValueError("Parent differs from saved model")
        check()
        session = create_session(weights,"cuda",Path(folder)/"trace")
        def view(crop):
            tensor,padding = prepare(crop)
            check()
            start = time.monotonic()
            final = session.run(None,{"images":tensor})[0]
            calls.append(round(1000*(time.monotonic()-start),2))
            return final,padding
        result = validation_frame(image,labels(record["targets"],image.size),view)
        trace = trace_summary(json.loads(Path(session.end_profiling()).read_text()))
    replay = [dict(box=list(d["box"]),score=round(d["score"],5)) for d in result["tiled"]["detections"]]
    if replay!=saved["detections"]:
        raise ValueError("Tiled validation differs from scheduled import")
    return dict(full=result["full"]["counts"],tiled=result["tiled"]["counts"],
                trace=trace,forward_ms=calls,identical=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    args = parser.parse_args()
    config = json.loads((ROOT/"config.json").read_text())
    print(json.dumps(run(Store(ROOT/config["database"],config),args.prefix)))
