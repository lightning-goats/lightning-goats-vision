"""Synthetic-only CUDA → guarded numeric fit → CUDA rehearsal. No database or model writes."""
from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image, ImageDraw

from dashboard import ROOT
from detection import create_session, MEGADETECTOR, prepare
from detector_features import instrument
from fit_guard import healthy, public_stats, reserve_reader, timer_gap
from goat_head import apply, RECIPE, sample
from gpu_trace import trace_summary
from head_pipe import guarded_fit
from profile_trial import available
from recognition import digest
from snapshot_review import SnapshotGuard
from vision_control import OverlayGate


def fixture(offset):
    image = Image.new("RGB",(640,640),(96,144,90))
    draw = ImageDraw.Draw(image)
    for side, center in ((36,100),(90,290),(180,480)):
        x,y = center+offset,center-offset
        draw.rectangle((x-side//2,y-side//2,x+side//2,y+side//2), fill=(30,30,30))
    return image


def synthetic_targets(boxes):
    # Select one decoded anchor per grid as artificial truth to exercise the optimizer.
    # Never used for evaluating detection quality.
    rows = []
    for index in (12*80+12,6400+18*40+18,8000+15*20+15):
        a,b,c,d = map(float,boxes[index])
        if not (0<=a<c<=640 and 0<=b<d<=640):
            raise ValueError("Unexpected synthetic anchor")
        rows.append([0,(a+c)/1280,(b+d)/1280,(c-a)/640,(d-b)/640])
    return rows


def run(check):
    start = time.monotonic()
    check()
    parent = (ROOT/"local/models/mdv6.onnx").read_bytes()
    graph, heads = instrument(parent)
    rng = np.random.default_rng(RECIPE["seed"])
    traces, samples = [], []
    with TemporaryDirectory() as folder:
        def forward(session, offset, trace):
            tensor, padding = prepare(fixture(offset))
            check()
            outputs = session.run(None,{"images":tensor})
            if trace:
                traces.append(trace_summary(json.loads(Path(session.end_profiling()).read_text())))
            return outputs,padding

        check()
        session = create_session(graph,"cuda",Path(folder)/"sample")
        for offset in (-8,0,8):
            outputs,padding = forward(session,offset,not samples)
            targets = synthetic_targets(outputs[1][0])
            samples.append(sample(outputs,heads,padding,targets,rng))
        del session,graph,outputs
        check()
        result = guarded_fit(samples,heads)
        check()
        parameters = result.pop("parameters")
        if not all(level["adapted"] for level in result["levels"]):
            raise ValueError("Expected all fixture classifiers to change")
        candidate = apply(parent,parameters)
        checksum = sha256(candidate).hexdigest()
        if checksum==MEGADETECTOR:
            raise ValueError("No change in candidate")
        check()
        session = create_session(candidate,"cuda",Path(folder)/"rebuilt")
        outputs,_ = forward(session,16,True)
        final = outputs[0]
        if final.ndim!=3 or final.shape[0]!=1 or final.shape[-1]!=6 or not np.isfinite(final).all():
            raise ValueError("Invalid candidate output")
        del session
    check()
    return dict(timestamp=datetime.now(UTC).isoformat(),synthetic=True, frames=len(samples),
                parent=MEGADETECTOR, candidate=checksum, parameters_sha256=digest(parameters),
                fit=result, traces=traces, elapsed_s=round(time.monotonic()-start,3))


def main():
    if any(os.environ.get(k)!="1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")):
        raise SystemExit("Single-thread mode required")
    gate, guard = OverlayGate(), SnapshotGuard()
    def check():
        available()
        guard()
        available()
        if not gate.allows_output() or not healthy(public_stats(ROOT/"local/obs-counters.json")):
            raise RuntimeError("Vision disabled or OBS unavailable or degraded")
    with reserve_reader(ROOT/"local") as acquired:
        if not acquired or not timer_gap(lead_seconds=85):
            raise SystemExit("Reader or timer gap unavailable")
        print(json.dumps(run(check),allow_nan=False))


if __name__=="__main__":
    main()
