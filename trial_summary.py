"""Summarize a local reader report without exposing source identifiers or images."""

import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(report):
    if report["status"] != "measured" or not report.get("detections"):
        raise ValueError("A completed inference trial is required")
    duration = report["comparison"]["candidate_duration_s"]
    rows = report["detections"]
    fresh = [r for r in rows if not r["expired"]]
    result = {"seconds": duration, "fresh_hz": round(len(fresh)/duration, 3),
              "frames_at_40": sum(r["proposals"] > 0 for r in fresh)}
    if all("at_20" in r for r in rows):
        result["frames_at_20"] = sum(r["at_20"] > 0 for r in fresh)
        result["additional_boxes_at_20"] = sum(r["at_20"]-r["proposals"] for r in fresh)
    if report["detector"]["tracking"]:
        counts = Counter(t["id"] for r in fresh for t in r["tracks"])
        result.update(unique_tracks=len(counts), repeated_tracks=sum(n > 1 for n in counts.values()),
                      observations=sum(counts.values()),
                      blocked=sum(t["blocked"] for r in fresh for t in r["tracks"]))
    for phase in ("baseline", "reader"):
        window = [r for r in report["samples"] if r["phase"] == phase]
        throttle = [r["cpu"]["throttle_total"] for r in window]
        result[phase] = {"intervals": len(window)-1,
                         "throttled_intervals": sum(b > a for a,b in zip(throttle, throttle[1:])),
                         "peak_cpu_c": max(r["cpu"]["cpu_c"] for r in window),
                         "peak_gpu_c": max(r["gpu"]["gpu_c"] for r in window),
                         "min_free_mib": min(r["gpu"]["free_mib"] for r in window)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(summarize(json.loads(parser.parse_args().path.read_text())), indent=2))
