"""Check the pinned Python GPU environment and link the provider without running a model."""

import argparse
import ctypes as c
from importlib import metadata
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent


def check():
    versions = {}
    for line in (ROOT / "gpu.lock").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        package, expected = line.split("==")
        versions[package] = metadata.version(package)
        if versions[package] != expected:
            raise RuntimeError(f"Expected {package} {expected}, got {versions[package]}")
    if any(dist.name == "onnxruntime" for dist in metadata.distributions()):
        raise RuntimeError("A CPU-only wheel is installed in the GPU environment")
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("No CUDA provider")
    ort.preload_dlls(directory="")
    capi = Path(ort.__file__).parent / "capi"
    c.CDLL(str(capi / "libonnxruntime_providers_shared.so"))
    c.CDLL(str(capi / "libonnxruntime_providers_cuda.so"))
    cuda = c.c_int()
    code = c.CDLL("libcudart.so.12").cudaRuntimeGetVersion(c.byref(cuda))
    cudnn_version = c.CDLL("libcudnn.so.9").cudnnGetVersion
    cudnn_version.restype = c.c_size_t
    cudnn = cudnn_version()
    if code or cuda.value != 12080 or cudnn != 90800:
        raise RuntimeError(f"Unexpected CUDA runtime {cuda.value}, status {code}, cuDNN {cudnn}")
    return {"packages": versions, "cuda": cuda.value, "cudnn": cudnn,
            "provider_linked": True, "detector_inference_tested": False}


def smoke():
    """Run the tiny ORT example graph once, with no live inputs or camera access."""
    import numpy as np
    from onnxruntime.datasets import get_example
    from detection import create_session
    from host_pressure import defer_reason
    from pascal_probe import check_headroom, telemetry

    check_headroom(telemetry())
    cause = defer_reason(max_wait=45)
    if cause:
        raise RuntimeError(cause)
    before = telemetry()
    check_headroom(before)
    inputs = np.linspace(-4., 4., 60, dtype=np.float32).reshape(3, 4, 5)
    expected = 1 / (1 + np.exp(-inputs))
    with tempfile.TemporaryDirectory() as folder:
        session = create_session(get_example("sigmoid.onnx"), "cuda", Path(folder) / "trace")
        outputs = session.run(None, {"x": inputs})[0]
        events = json.loads(Path(session.end_profiling()).read_text())
        after = telemetry()
    executed = any(event.get("cat") == "Node" and
                   event.get("args", {}).get("provider") == "CUDAExecutionProvider" and
                   event["args"].get("op_name") == "Sigmoid" for event in events)
    if not executed or outputs.shape != expected.shape or not np.allclose(outputs, expected, atol=1e-6, rtol=0):
        raise RuntimeError("CUDA Sigmoid execution or numeric parity failed")
    return {"operation": "CUDA Sigmoid", "values": int(outputs.size),
            "max_absolute_error": float(np.max(np.abs(outputs - expected))),
            "sampled_vram_delta_mib": before["free_mib"] - after["free_mib"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Also run a guarded synthetic CUDA kernel")
    args = parser.parse_args()
    result = check()
    if args.smoke:
        result["smoke"] = smoke()
    print(json.dumps(result, indent=2))
