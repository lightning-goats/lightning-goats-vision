"""Bounded in-memory transfer from CUDA sampling to a guarded NumPy fit."""
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

from fit_guard import FitGuard

ROOT = Path(__file__).resolve().parent
# At most 20 scenes with 48 positives and 48 negatives per level.
MAX_ROWS = 20 * 96
WIDTH = 129
HEADER = struct.Struct("<4sIII")
LIMIT = HEADER.size + 3*(MAX_ROWS+1)*WIDTH*4


def pack(samples, heads):
    import numpy as np
    if not 1 <= len(samples) <= 20 or len(heads)!=3 or any(len(s)!=3 for s in samples):
        raise ValueError("Invalid detector batch")
    bodies, counts = [], []
    for batches, (weight,bias) in zip(zip(*samples),heads,strict=True):
        x,y = (np.concatenate(parts) for parts in zip(*batches))
        if (x.shape != (len(y),128) or y.ndim!=1 or len(y)>MAX_ROWS or
                weight.shape!=(3,128) or bias.shape!=(3,)):
            raise ValueError("Invalid feature dimensions")
        counts.append(len(y))
        data = np.vstack((np.r_[weight[0],bias[0]],np.column_stack((x,y)))).astype("<f4")
        bodies.append(data.tobytes())
    return HEADER.pack(b"LG01",*counts) + b"".join(bodies)


def optimize(data, check):
    import numpy as np
    from head_optimizer import fit_level, RECIPE
    if not HEADER.size <= len(data) <= LIMIT:
        raise ValueError("Invalid transfer length")
    magic,*counts = HEADER.unpack_from(data)
    if (magic!=b"LG01" or max(counts)>MAX_ROWS or
            len(data)!=HEADER.size+(sum(counts)+3)*WIDTH*4):
        raise ValueError("Invalid transfer header")
    rows = np.frombuffer(data, dtype="<f4", offset=HEADER.size).reshape(-1,WIDTH)
    if not np.isfinite(rows).all():
        raise ValueError("Invalid activations")
    start = time.monotonic()
    last = start
    def checkpoint():
        nonlocal last
        if time.monotonic()-last >= .1:
            check()
            last = time.monotonic()
    parameters, levels = [], []
    for count in counts:
        check()
        original = rows[:1,:128],rows[:1,128]
        x,y = rows[1:count+1,:128],rows[1:count+1,128].astype(float)
        if not np.isin(y,(0,1)).all():
            raise ValueError("Invalid sampled labels")
        vector,stats = fit_level([(x,y)],original,checkpoint)
        levels.append(stats)
        parameters.append(vector)
        rows = rows[count+1:]
    check()
    if not any(v is not None for v in parameters):
        raise ValueError("No trainable levels")
    return dict(parameters=parameters, levels=levels, recipe=RECIPE, numpy=np.__version__,
                input_sha256=sha256(data).hexdigest(), elapsed_s=round(time.monotonic()-start,3))


def guarded_fit(samples, heads):
    from head_optimizer import RECIPE
    unit = Path(Path("/proc/self/cgroup").read_text().strip().split("::",1)[1]).name
    if not unit.startswith("goat-staged-") or not unit.endswith(".service"):
        raise RuntimeError("Expected a transient staged service")
    payload = pack(samples,heads)
    cmd = ["systemd-run","--user","--quiet","--pipe","--wait","--working-directory="+str(ROOT),
           "-p","BindsTo="+unit,"-p","After="+unit,"-p","Nice=19","-p","CPUQuota=10%",
           "-p","MemoryMax=256M","-p","RuntimeMaxSec=35","-p","UMask=0077",
           "-p","IOSchedulingClass=idle","-E","OPENBLAS_NUM_THREADS=1","-E","OMP_NUM_THREADS=1",
           str(ROOT/".venv/bin/python"),str(ROOT/"head_pipe.py")]
    result = subprocess.run(cmd,input=payload,stdout=subprocess.PIPE,check=True,timeout=40)
    report = json.loads(result.stdout)
    if report["input_sha256"] != sha256(payload).hexdigest() or report["recipe"]!=RECIPE:
        raise ValueError("Mismatched fit result")
    return report


if __name__ == "__main__":
    if any(os.environ.get(k)!="1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")):
        raise SystemExit("Single-thread mode required")
    guard = FitGuard()
    def check():
        reason = guard.reason()
        if reason:
            raise SystemExit(reason)
    with redirect_stdout(sys.stderr):
        check()
        data = sys.stdin.buffer.read(LIMIT+1)
        check()
        result = optimize(data,check)
    print(json.dumps(result,allow_nan=False))
