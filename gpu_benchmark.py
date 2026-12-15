"""Compare CPU and CUDA detection on one retained JPEG while OBS is closed."""

import argparse
from collections import Counter
from datetime import datetime, UTC
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
import time

from host_pressure import cpu_state, defer_reason, obs_running
from pascal_probe import check_headroom, telemetry
from regions import iou
from snapshot_archive import describe, cutoff, MAX_JPEG
from vision_control import collection_allowed


ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"


def idle():
    if not collection_allowed() or obs_running():
        raise RuntimeError("Deferred while OBS is running or vision is disabled")


def check_interval(initial, gpu):
    idle()
    now = cpu_state()
    if not now or now["cpu_c"] >= now["critical_c"] - 8 or now["throttle_total"] != initial["throttle_total"]:
        raise RuntimeError("Lost CPU thermal headroom")
    if gpu["gpu_c"] >= 80 or gpu["free_mib"] < 1024:
        raise RuntimeError("Lost GPU thermal or memory headroom")
    return now


def trace_summary(events):
    counts = Counter()
    convolutions = Counter()
    for event in events:
        if event.get("cat") != "Node":
            continue
        args = event.get("args", {})
        provider = args.get("provider")
        if provider:
            counts[provider] += 1
            if "conv" in args.get("op_name", "").lower():
                convolutions[provider] += 1
    if not convolutions["CUDAExecutionProvider"]:
        raise RuntimeError("Profile contains no CUDA convolution. Rejecting GPU timing")
    return {"nodes": dict(counts), "convolutions": dict(convolutions)}


def compare_boxes(reference, observed):
    if not reference or len(reference) != len(observed):
        raise ValueError("Empty or different proposal counts")
    remaining = list(observed)
    matches = []
    for expected in sorted(reference, key=lambda p: -p.score):
        best = max(remaining, key=lambda p: iou(expected.box, p.box))
        overlap = iou(expected.box, best.box)
        difference = abs(expected.score - best.score)
        if not (overlap >= .90 and difference <= .02):
            raise ValueError("GPU proposal outside CPU parity tolerances")
        remaining.remove(best)
        matches.append((overlap, difference))
    return {"matched": len(matches), "min_iou": min(i for i, _ in matches),
            "max_score_difference": max(d for _, d in matches)}


def run(path, samples, result, workspace):
    idle()
    from PIL import Image
    from detection import Detector, ort
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CUDA provider unavailable")
    if path.parent.resolve() != (LOCAL / "recordings" / "instar").resolve():
        raise ValueError("Use a retained INSTAR receipt")
    receipt = describe(path, cutoff(LOCAL))
    if not receipt:
        raise ValueError("Expired or unavailable receipt")
    with path.open("rb") as source:
        raw = source.read(MAX_JPEG + 1)
    if len(raw) > MAX_JPEG or sha256(raw).hexdigest() != receipt["session"]:
        raise ValueError("Changed receipt")
    with Image.open(BytesIO(raw), formats=["JPEG"]) as frame:
        if frame.width * frame.height > 4_000_000:
            raise ValueError("Unexpected source size")
        image = frame.convert("RGB")
    result.update(ort=ort.__version__, source=receipt["session"], resolution=image.size,
                  threshold=.4, tiled=False, iterations=samples, warmup=1, input_size=640)
    check_headroom(telemetry())
    reason = defer_reason(max_wait=30)
    if reason:
        raise RuntimeError(reason)
    initial = cpu_state()
    if not initial or initial["throttle_total"] is None:
        raise RuntimeError("Thermal telemetry unavailable")
    baseline = telemetry()
    check_headroom(baseline)
    result.update(initial_cpu=initial, initial_gpu=baseline)
    reference = None
    for backend in ("cpu", "cuda"):
        check_interval(initial, telemetry())
        profile = workspace / "trace" if backend == "cuda" else None
        metrics = {"ms": [], "gpu": [], "cpu_c": []}
        result[backend] = metrics
        start = time.monotonic()
        detector = Detector(LOCAL / "models" / "mdv6.onnx", backend=backend, profile_prefix=profile)
        result["model"] = detector.checksum
        metrics["load_ms"] = round((time.monotonic() - start) * 1000, 2)
        for index in range(samples + 1):
            check_interval(initial, telemetry())
            start = time.monotonic()
            proposals = detector.detect(image, threshold=.4)
            elapsed = round((time.monotonic() - start) * 1000, 2)
            gpu = telemetry()
            metrics["gpu"].append(gpu)
            metrics["cpu_c"].append(check_interval(initial, gpu)["cpu_c"])
            if index == 0:
                metrics["first_ms"] = elapsed
                if backend == "cuda":
                    trace = Path(detector.session.end_profiling())
                    metrics["trace"] = trace_summary(json.loads(trace.read_text()))
                else:
                    reference = proposals
            else:
                metrics["ms"].append(elapsed)
            metrics["parity"] = compare_boxes(reference, proposals)
        metrics["median_ms"] = median(metrics["ms"])
        metrics["p95_ms"] = sorted(metrics["ms"])[math.ceil(.95 * samples)-1]
        metrics["sampled_vram_delta_mib"] = baseline["free_mib"] - min(x["free_mib"] for x in metrics["gpu"])
        del detector
    result["speedup"] = result["cpu"]["median_ms"] / max(.001, result["cuda"]["median_ms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--samples", type=int, choices=range(1, 31), default=10)
    args = parser.parse_args()
    os.umask(0o077)
    if shutil.disk_usage(LOCAL).free < 11 * 1024**3:
        parser.error("Insufficient disk headroom")
    started = datetime.now(UTC)
    path = LOCAL / started.strftime("detector-comparison-%Y%m%dT%H%M%S%fZ.json")
    report = {"started": started.isoformat(), "status": "interrupted",
              "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
    path.write_text(json.dumps(report))
    try:
        with TemporaryDirectory(dir=LOCAL) as folder:
            run(args.receipt, args.samples, report, Path(folder))
        report["status"] = "parity passed"
    except Exception as error:
        report.update(status="incomplete", reason=str(error)[:500])
    report["ended"] = datetime.now(UTC).isoformat()
    path.write_text(json.dumps(report, indent=2))
    print(path, report["status"], report.get("reason", ""))
    if report["status"] != "parity passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
