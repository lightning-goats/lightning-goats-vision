# GPU verification on the Dell

Detection defaults to CUDA. A missing CUDA provider or failed provider
initialization stops the run. The unattended importer rejects CPU mode.
The archived recording and foreground still commands accept an explicit
`--backend cpu` for comparison when OBS is closed. JPEG capture, review and dashboard replay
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
The GPU warmup trace must show convolution on CUDA and zero convolutions
on any other provider. CPU support nodes are counted separately.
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
uses CUDA 12.8 and cuDNN 9. [NVIDIA's cuDNN 9.8 support
matrix](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.8.0/reference/support-matrix.html)
includes compute capability 6.1. Ubuntu 26.04 is outside its listed
Ubuntu versions. On the Dell, NVIDIA's cuobjdump 12.8.90 utility
listed 200 sm_60 ELF entries in the Linux x86-64 CPython 3.14
provider wheel (SHA-256
`af9dd7ef92d94c75e5523cf070e180f3d8cdbb2fc007dcea97ba71b03e3b96d6`).
Static inspection and library loading are prerequisites. Only a trace
from a successful inference verifies GPU placement.

The first environment used cuDNN 9.11.0.98. The 60-value CUDA sigmoid
test passed with maximum absolute error 7.45 × 10⁻⁸. The first real
convolution in MDV6 failed with `CUDNN_STATUS_EXECUTION_FAILED`.
Explicit library paths and a different algorithm search with TF32
disabled produced the same failure. The cuDNN precompiled library
contained 279 sm_61 entries. A [similar Pascal failure in another
runtime](https://github.com/patrick-kidger/equinox/issues/1166)
motivated testing an earlier cuDNN build. No host driver change was
made. Keep the real convolution check even when the sigmoid passes.

Inspect the local [ONNX Runtime MIT license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE)
and vendor package terms, including the [CUDA Toolkit license](https://docs.nvidia.com/cuda/eula/index.html)
and [cuDNN agreement](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html)
before any redistribution. This repository distributes no vendor binaries.
No change to the system driver or host toolkit is needed for this setup.

## GPU use during a broadcast

The operator requested CUDA during streams. OBS process detection now
limits the automatic importer to one stored image per run. No CPU
detector is allowed during an OBS session. Loading, decoding, resizing,
filtering and database writes still need CPU time. ONNX can place
individual support operators on the CPU. The first forward pass must
show actual convolution operations on CUDA or the image is rejected.

The importer checks for three quiet seconds over at most 30 seconds
before session creation, then one quiet second over at most 12 seconds
before each full or tiled pass. Quiet means no new core or package
throttle counts and temperature below the reported CPU limit by more
than 2 °C. This accommodates the observed hot host without treating a
high average CPU temperature alone as a reason to stop GPU work.
Capture has its own [more conservative conditions](CAMERA.md).

The initial headroom check requires 2304 MiB free. Subsequent passes
stop below 1024 MiB free or over 2048 MiB sampled growth. GPU temperature
must be below 80 °C, GPU utilization below 40% and encoder utilization
below 50%. These provisional deferral thresholds are independent of the
release criteria. They cannot establish broadcast stability. Logs
distinguish a deferral from a failed inference. Guard waits are included
in the importer's reported image duration. The per-pass `forward_ms`
array measures synchronous ONNX calls only, including transfers. The
first pass is cold and profiled. The next four use overlapping tiles.
The dashboard displays their sum. Use the separate offline benchmark
for repeated full-view latency.

The dashboard reads process presence and recent output markers in the
matching Snap OBS log. It shows the time of the last known event in Dell
local time. An open process, a successful connection message or a lack
of new log entries cannot establish uninterrupted streaming.

Run `local/gpu-env/bin/python check_gpu_libraries.py --smoke` under a
resource-limited scope to additionally verify a 60-value sigmoid graph
against a numeric reference and its CUDA execution trace.

## Guarded saved-image result

With cuDNN 9.8.0.87 the service completed an actual 1280 × 720 JPEG
on the GTX 1050 Ti Max-Q while OBS was open. The first-pass trace
reported 590 CUDA nodes including all 230 convolutions and no CPU
nodes. The importer stored two unlabelled animal proposals at a 0.40
threshold. Operator review determines whether they are useful.

The cold first call took 3298 ms. Four following tiles took 89, 173,
96 and 166 ms. Together the synchronous model calls used 3822 ms of
the 25988 ms spent in detection including guard waits, preparation,
profiling and filtering. The complete service took 38.410 seconds.
This single cold-start sample does not measure a sustained frame rate.
See [the monitored window](M1.md#one-guarded-gpu-import) for the
observed resource limits.
