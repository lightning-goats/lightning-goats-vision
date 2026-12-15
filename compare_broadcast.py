"""Compare operator-recorded cumulative OBS counters without connecting to OBS."""

import argparse
import json
from pathlib import Path


METRICS = {
    "rendering_lag": ("rendering_missed", "rendering_total"),
    "encoding_lag": ("encoding_skipped", "encoding_total"),
    "network_drops": ("network_dropped", "network_total"),
}


def measurement(window, numerator, denominator):
    if any(window.get(endpoint, {}).get(counter) is None
           for endpoint in ("start", "end") for counter in (numerator, denominator)):
        return {"status": "unavailable"}
    counters = [window[endpoint][counter] for endpoint in ("start", "end")
                for counter in (numerator, denominator)]
    if any(type(counter) is not int or counter < 0 for counter in counters):
        return {"status": "invalid counters"}
    missed_start, total_start, missed_end, total_end = counters
    missed = missed_end - missed_start
    total = total_end - total_start
    if not 0 <= missed <= total or missed_start > total_start or missed_end > total_end:
        return {"status": "invalid counters or reset"}
    if total == 0:
        return {"status": "no frames"}
    return {"status": "measured", "count": missed, "total": total,
            "percent": 100 * missed / total}


def compare(baseline, candidate):
    if not baseline.get("settings_id") or baseline.get("settings_id") != candidate.get("settings_id"):
        raise ValueError("Record the same settings_id for matched OBS settings and scene")
    if any(type(window.get("duration_s")) not in (int, float) or window["duration_s"] <= 0
           for window in (baseline, candidate)):
        raise ValueError("Each window needs a positive duration_s")
    result = {"baseline_duration_s": baseline["duration_s"],
              "candidate_duration_s": candidate["duration_s"], "metrics": {}}
    for name, counters in METRICS.items():
        before = measurement(baseline, *counters)
        after = measurement(candidate, *counters)
        metric = {"baseline": before, "candidate": after}
        if before["status"] == after["status"] == "measured":
            numerator = 1000 * (after["count"] * before["total"] -
                                before["count"] * after["total"])
            denominator = before["total"] * after["total"]
            metric["change_percentage_points"] = numerator / denominator / 10
            if name != "network_drops":
                metric["within_initial_lag_target"] = numerator <= denominator
        result["metrics"][name] = metric
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        result = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
