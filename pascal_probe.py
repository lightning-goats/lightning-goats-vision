"""One offline forward pass through the demo centroid classifier, using only libcuda."""

import ctypes as c
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import subprocess
import time

from host_pressure import defer_reason, cpu_state
from recognition import NAMES, digest, predict, validate
from recognition_demo import fixture
from vision_control import collection_allowed


# One block, one thread per (query, class) pair, six float32 features.
# The input layout is [5 x 6 prototypes][6 x 6 queries][6 x 5 scores].
KERNEL = b"""
.version 6.0
.target sm_61
.address_size 64
.visible .entry classify(.param .u64 data) {
    .reg .b64 base, a, b, outptr;
    .reg .u32 i, label, row, n;
    .reg .f32 x, y, score;
    .reg .pred again;
    ld.param.u64 base, [data];
    mov.u32 i, %tid.x;
    rem.u32 label, i, 5;
    div.u32 row, i, 5;
    mul.wide.u32 a, label, 24;
    add.u64 a, a, base;
    mul.wide.u32 b, row, 24;
    add.u64 b, b, base;
    add.u64 b, b, 120;
    mov.f32 score, 0f00000000;
    mov.u32 n, 6;
  loop:
    ld.global.f32 x, [a];
    ld.global.f32 y, [b];
    fma.rn.f32 score, x, y, score;
    add.u64 a, a, 4;
    add.u64 b, b, 4;
    sub.u32 n, n, 1;
    setp.ne.u32 again, n, 0;
    @again bra loop;
    mul.wide.u32 outptr, i, 4;
    add.u64 outptr, outptr, base;
    st.global.f32 [outptr+264], score;
    ret;
}
"""


def telemetry():
    raw = subprocess.check_output([
        "nvidia-smi", "-i", "0", "--query-gpu=name,compute_cap,memory.free,temperature.gpu,utilization.gpu,utilization.encoder",
        "--format=csv,noheader,nounits"], text=True, timeout=4)
    name, sm, free, temperature, busy, encoder = [item.strip() for item in raw.split(",")]
    return {"name": name, "sm": sm, "free_mib": int(free), "gpu_c": int(temperature),
            "busy_pct": int(busy), "encoder_pct": int(encoder)}


def check_headroom(gpu):
    if not collection_allowed():
        raise RuntimeError("Vision disabled")
    if gpu["sm"] != "6.1" or "1050 Ti" not in gpu["name"]:
        raise RuntimeError("Expected the configured Pascal GPU")
    if gpu["free_mib"] < 2304 or gpu["gpu_c"] >= 80 or gpu["busy_pct"] >= 40 or gpu["encoder_pct"] >= 50:
        raise RuntimeError("Insufficient GPU headroom")


def driver_forward(values):
    if len(values) != 66:
        raise ValueError("Expected five centroids and six queries of six features each")
    cuda = c.CDLL("libcuda.so.1")

    def call(name, *args):
        code = getattr(cuda, name)(*args)
        if code:
            raise RuntimeError(f"{name} failed with CUDA code {code}")

    ctx, module, function, device_ptr = (c.c_void_p() for _ in range(4))
    device = c.c_int()
    call("cuInit", 0)
    call("cuDeviceGet", c.byref(device), 0)
    call("cuCtxCreate_v2", c.byref(ctx), 4, device)  # blocking sync, isolated context
    try:
        call("cuModuleLoadData", c.byref(module), c.c_char_p(KERNEL))
        call("cuModuleGetFunction", c.byref(function), module, c.c_char_p(b"classify"))
        buffer = (c.c_float * 96)(*values, *([math.nan] * 30))
        size = c.c_size_t(c.sizeof(buffer))
        call("cuMemAlloc_v2", c.byref(device_ptr), size)
        call("cuMemcpyHtoD_v2", device_ptr, buffer, size)
        arguments = (c.c_void_p * 1)(c.addressof(device_ptr))
        call("cuLaunchKernel", function, 1, 1, 1, 30, 1, 1, 0, None, arguments, None)
        call("cuMemcpyDtoH_v2", buffer, device_ptr, size)
        return list(buffer[66:])
    finally:
        call("cuCtxDestroy_v2", ctx)


def probe(report, forward=driver_forward):
    manifest, embeddings, _ = fixture()
    model = report["artifact"]
    if (not report["synthetic"] or model["algorithm"] != "cosine-centroid-v1"
            or digest(model) != report["model_sha256"] or report["embedding_input"] != digest(embeddings)
            or report["dataset_manifest"] != digest(manifest)):
        raise ValueError("Expected the saved synthetic recognition demo")
    centroids = model["centroids"]
    vectors = [centroids[name] for name in NAMES]
    queries = [v for _, v in validate(manifest, embeddings)["holdout"] if v is not None]
    if len(queries) != 6 or any(len(row) != 6 for row in vectors + queries):
        raise ValueError("Unexpected probe dimensions")
    expected = [math.sumprod(v, q) for q in queries for v in vectors]
    start = time.monotonic()
    scores = forward([x for row in vectors + queries for x in row])
    elapsed = time.monotonic() - start
    if len(scores) != 30 or not all(math.isfinite(x) for x in scores):
        raise ValueError("Missing GPU output")
    worst = max(abs(a - b) for a, b in zip(scores, expected))
    if worst > 1e-5:
        raise ValueError("GPU similarity disagrees with reference")
    config = model["config"]
    for i, query in enumerate(queries):
        top, second, *_ = sorted(zip(scores[5*i:5*i+5], NAMES), reverse=True)
        label = top[1] if top[0] >= config["minimum_similarity"] and top[0]-second[0] >= config["margin"] else "Abstain"
        if label != predict(centroids, query, config):
            raise ValueError("GPU decision disagrees with reference")
    return {"model": report["model_sha256"], "scores": len(scores), "decisions": len(queries),
            "max_error": worst, "cold_seconds": round(elapsed, 4)}


def main():
    report = json.loads(Path("local/recognition-demo/permissive-report.json").read_text())
    result = {"utc": datetime.now(UTC).isoformat(), "test": "synthetic centroid · CUDA driver"}
    try:
        result["before"] = telemetry()
        check_headroom(result["before"])
        reason = defer_reason(max_wait=45)
        if reason:
            raise RuntimeError(reason)
        check_headroom(telemetry())
        result["cpu"] = cpu_state()
        result.update(probe(report), state="passed")
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
        result.update(state="incomplete", reason=str(error))
    print(json.dumps(result))
    if result["state"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
