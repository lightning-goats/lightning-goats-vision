"""Exercise the real detector optimizer with synthetic activations and no model output."""

import json
import os
import time

from fit_guard import diagnostic


def trial(check, *, frames=20):
    if type(frames) is not int or not 1 <= frames <= 20:
        raise ValueError("Expected 1 to 20 simulated scenes")
    check()
    import numpy as np
    from head_optimizer import RECIPE, fit_level
    from recognition import digest
    check()
    rng = np.random.default_rng(RECIPE["seed"])
    start = time.monotonic()
    results = []
    checks = 0
    previous = start
    longest = 0

    def checkpoint(force=False):
        nonlocal checks, previous, longest
        now = time.monotonic()
        if force or now - previous >= .1:
            longest = max(longest, now-previous)
            check()
            previous = time.monotonic()
            checks += 1

    for level in range(3):
        check()
        previous = time.monotonic()
        batches = []
        for _ in range(frames):
            # Eight marked goats, six anchors each, spread evenly across three levels.
            positives = 8 * RECIPE["positives_per_target"] // 3
            negatives = RECIPE["negatives_per_level"]
            y = np.r_[np.ones(positives), np.zeros(negatives)]
            x = rng.standard_normal((len(y),128), dtype=np.float32)
            x[:,level] += y
            batches.append((x,y))
            checkpoint()
        original = (np.zeros((3,128),np.float32), np.zeros(3,np.float32))
        vector, stats = fit_level(batches,original,checkpoint)
        checkpoint(True)
        if not stats["adapted"] or vector[level] <= 0:
            raise ValueError("Synthetic signal missing")
        results.append(dict(**stats, digest=digest(vector)))
    return dict(synthetic=True, frames=frames, recipe=RECIPE, levels=results,
                elapsed_s=round(time.monotonic()-start,3), checkpoints=checks,
                longest_compute_ms=round(1000*longest,2), numpy=np.__version__)


if __name__ == "__main__":
    if any(os.environ.get(k) != "1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")):
        raise SystemExit("Use single-thread BLAS and OpenMP")
    with diagnostic(True) as check:
        report = trial(check)
        check()
        print(json.dumps(report))
