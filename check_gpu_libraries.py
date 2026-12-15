"""Check the pinned Python GPU environment and link the provider without running a model."""

import ctypes as c
from importlib import metadata
import json
from pathlib import Path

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
    if code or cuda.value != 12080 or cudnn != 91100:
        raise RuntimeError(f"Unexpected CUDA runtime {cuda.value}, status {code}, cuDNN {cudnn}")
    return {"packages": versions, "cuda": cuda.value, "cudnn": cudnn,
            "provider_linked": True, "detector_inference_tested": False}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
