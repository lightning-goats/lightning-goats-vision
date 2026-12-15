"""Verify that the detector executed convolution kernels on CUDA."""

from collections import Counter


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
    if set(convolutions) != {"CUDAExecutionProvider"}:
        raise RuntimeError("Detector convolution executed outside CUDA")
    return {"nodes": dict(counts), "convolutions": dict(convolutions)}
