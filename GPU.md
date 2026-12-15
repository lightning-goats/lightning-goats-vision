# GPU verification on the Dell

Detection defaults to CUDA. A missing CUDA provider or failed provider
initialization stops the run. The unattended importer rejects CPU mode.
The archived recording and foreground still commands accept an explicit
`--backend cpu` for comparison. JPEG capture, review and dashboard replay
do not require the detector runtime.

## Driver smoke test

The Dell reports a GTX 1050 Ti Max-Q, compute capability 6.1, driver
580.196.07 and 4096 MiB VRAM. The existing CPU environment lists Azure
and CPU providers only. After generating the [synthetic example](M3.md),
run the following from the checkout.

```sh
python3 pascal_probe.py
```

The probe loads the saved cosine classifier, verifies its model and
fixture digests and uses the existing [CUDA driver
API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html)
to execute one block of 30 threads on the GPU. It compares every
similarity and all six resulting decisions with the CPU. It requires
thermal headroom and does no training or camera I/O. The first trial
used the synthetic permissive model. All six decisions agreed and the
maximum absolute score error was 2.62 × 10⁻⁸. The cold 0.358 s includes
context and kernel setup. This establishes basic driver execution only.
Detector throughput, recognition on unseen animals and live coexistence
with NVENC need independent measurements.

## Detector comparison

Run only with OBS closed. Use a retained, checksum-matching camera
receipt with visible animals and the [pinned detector](M2.md). Set
`image` to its path. Use the isolated GPU environment for both backends.

```sh
systemd-run --user --scope --quiet -p CPUQuota=50% -p MemoryMax=2G \
  nice -n 15 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  local/gpu-env/bin/python gpu_benchmark.py "$image" --samples 10
```

Every attempt records a private report under `local/`. One full-frame
640-pixel warmup and ten timed passes per backend include resizing,
transfers, computation and proposal filtering. Decode is excluded.
The GPU warmup trace must show at least one convolution on CUDA. CPU
nodes are counted separately. A provider name alone is insufficient.
All proposals at score 0.40 must match the CPU reference one-to-one
with at least 0.90 IoU and at most 0.02 absolute score drift. Empty
results fail. This checks agreement, not detector accuracy.

The report includes median and p95 times, first-pass and load times,
CPU temperature, sampled free GPU memory and a speed ratio. Snapshot
memory differences can miss transient peaks. The 1 GiB CUDA arena
limit excludes the driver context and library allocations. Keep live
operation gated on the separate [broadcast measurements](M1.md).
A clean offline comparison cannot establish the broadcast budget.

## Reproduce the isolated runtime

Install the [detector weights](M2.md) and create an independent Python
environment. The CUDA wheel and the CPU wheel share an import name.
Keep the original CPU environment separate for offline comparisons.

```sh
python3 -m venv --without-pip local/gpu-env
python3 -m pip --python local/gpu-env/bin/python install --no-cache-dir --only-binary=:all: -r gpu.lock
python3 -m pip --python local/gpu-env/bin/python check
OPENBLAS_NUM_THREADS=1 local/gpu-env/bin/python check_gpu_libraries.py
```

The pinned [ONNX Runtime CUDA provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
uses CUDA 12.8 and cuDNN 9. [NVIDIA's cuDNN 9.11 support
matrix](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.11.0/reference/support-matrix.html)
includes compute capability 6.1. Ubuntu 26.04 is outside its listed
Ubuntu versions. On the Dell, NVIDIA's cuobjdump 12.8.90 utility
listed 200 sm_60 ELF entries in the Linux x86-64 CPython 3.14
provider wheel (SHA-256
`af9dd7ef92d94c75e5523cf070e180f3d8cdbb2fc007dcea97ba71b03e3b96d6`).
Static inspection and library loading are prerequisites. Only a trace
from a successful inference verifies GPU placement.

Inspect the local [ONNX Runtime MIT license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE)
and vendor package terms, including the [CUDA Toolkit license](https://docs.nvidia.com/cuda/eula/index.html)
and [cuDNN agreement](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html)
before any redistribution. This repository distributes no vendor binaries.
No change to the system driver or host toolkit is needed for this setup.
