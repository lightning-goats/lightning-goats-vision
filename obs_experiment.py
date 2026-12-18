"""Collect a bounded, private time series or compare paired OBS windows by sample index."""

import argparse
from datetime import datetime, UTC
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import time

from broadcast_window import window
from compare_broadcast import compare
from crop_queue import DEFAULT_RESERVE
from host_pressure import cpu_state, obs_processes
from obs_stats import connection, sample
from pascal_probe import telemetry
from vision_control import collection_allowed

ROOT = Path(__file__).resolve().parent
UNITS = ("snapshots", "review-import")


def collect(intervals):
    if not collection_allowed():
        raise RuntimeError("Vision disabled")
    folder = ROOT / "local"
    folder.mkdir(mode=0o700, exist_ok=True)
    config = ROOT / "config.json"
    reserve = json.loads(config.read_text()).get("reserve_bytes", DEFAULT_RESERVE) if config.exists() else DEFAULT_RESERVE
    if shutil.disk_usage(folder).free < reserve + 4 * 1024**2:
        raise OSError("Not enough recording reserve")
    target = folder / datetime.now(UTC).strftime("obs-window-%Y%m%dT%H%M%SZ.jsonl")
    print(target, flush=True)
    with connection() as ws, open(target, "x", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
        start = time.monotonic()
        for i in range(intervals + 1):
            time.sleep(max(0, start + 5*i - time.monotonic()))
            if not collection_allowed():
                break
            row = sample(ws)
            row.update(tick=i, offset=round(time.monotonic()-start, 3), cpu=cpu_state(), gpu=telemetry(),
                       obs_start=[p.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19]
                                  for p in obs_processes()])
            for unit in UNITS:
                row[unit] = subprocess.check_output(
                    ["systemctl", "--user", "show", "--value", "-p", "ActiveState",
                     "lightning-goats-" + unit + ".service"], timeout=2, text=True).strip()
            out.write(json.dumps(row) + "\n")
            out.flush()
            if not row["active"] or row["reconnecting"]:
                break


def resources(rows):
    data = {}
    for section, key in ((None, "render_ms"), (None, "fps"), ("cpu", "cpu_c"),
                         ("gpu", "busy_pct"), ("gpu", "free_mib"), ("gpu", "gpu_c"), ("gpu", "encoder_pct")):
        values = [(r[section] if section else r)[key] for r in rows]
        data[key] = {"min": min(values), "median": median(values), "max": max(values)}
    counts = [r["cpu"]["throttle_total"] for r in rows]
    data["throttle_intervals"] = (sum(a != b for a, b in zip(counts, counts[1:]))
                                  if None not in counts else None)
    data["samples"] = len(rows)
    data["units_active_samples"] = {name: sum(row[name] != "inactive" for row in rows) for name in UNITS}
    return data


def paired(rows, baseline, candidate, intervals, stage):
    end = candidate + intervals
    if (baseline < 0 or intervals < 1 or baseline+intervals >= candidate or end >= len(rows)
            or stage not in UNITS):
        raise ValueError("Use distinct ordered intervals inside the recording")
    span = rows[baseline:end+1]
    if any(r["tick"] != i for i, r in enumerate(span, baseline)):
        raise ValueError("Missing observation")
    window(span)  # Include the gap when checking for resets, scene changes or reconnects.
    before = rows[baseline:baseline+intervals+1]
    after = rows[candidate:end+1]
    if any(r[name] != "inactive" for name in UNITS for r in before):
        raise ValueError("Baseline contains scheduled work")
    if any(r[name] != "inactive" for name in UNITS if name != stage for r in after):
        raise ValueError("Another scheduled service overlaps the comparison")
    if (after[0][stage] != "inactive" or after[-1][stage] != "inactive"
            or not any(r[stage] == "activating" for r in after)
            or any(r[stage] not in ("inactive", "activating") for r in after)):
        raise ValueError("Need a complete observed oneshot service window")
    result = compare(window(before), window(after))
    result.update(stage=stage, baseline=window(before), candidate=window(after),
                  baseline_host=resources(before), candidate_host=resources(after))
    return result


def rehearsal_pair(rows, start, end, intervals):
    """Compare equal initial windows and report the whole rehearsal separately."""
    if start >= end or intervals < 1:
        raise ValueError("Invalid rehearsal times")
    before = [i for i,r in enumerate(rows) if datetime.fromisoformat(r["utc"]) <= start]
    after = [i for i,r in enumerate(rows) if datetime.fromisoformat(r["utc"]) >= end]
    if not before or not after:
        raise ValueError("Missing rehearsal boundaries")
    first, last = before[-1], after[0]
    baseline = first-intervals-1
    if baseline < 0 or last < first+intervals:
        raise ValueError("Insufficient baseline or rehearsal duration")
    span = rows[baseline:last+1]
    window(span)
    if any(r["tick"] != i or any(r[k] != "inactive" for k in UNITS)
           for i,r in enumerate(span,baseline)):
        raise ValueError("Missing observation or overlapping camera job")
    control = rows[baseline:first]
    initial = rows[first:first+intervals+1]
    full = rows[first:last+1]
    base = window(control)
    return dict(initial=compare(base,window(initial)), whole=compare(base,window(full)),
                baseline_host=resources(control), initial_host=resources(initial),
                whole_host=resources(full), ticks=[baseline,first,last])


def fit_pair(rows, job, intervals=12):
    """Bracket the last completed fit, allowing for whole-second job timestamps."""
    history = job["history"]
    if (job.get("guarded") is not True or job.get("kind") is not None or
            [r["state"] for r in history[-2:]] != ["running", "completed"]):
        raise ValueError("Expected a completed guarded identity fit")
    start, end = [datetime.fromisoformat(r["updated"]) for r in history[-2:]]
    ticks = [i for i, r in enumerate(rows) if datetime.fromisoformat(r["utc"]) <= start]
    if not ticks or end < start:
        raise ValueError("Missing fit start")
    candidate = ticks[-1]
    baseline = candidate - intervals - 1
    last = candidate + intervals
    if (intervals < 1 or baseline < 0 or last >= len(rows) or
            (datetime.fromisoformat(rows[last]["utc"]) - end).total_seconds() < 1):
        raise ValueError("Need complete windows around the fit")
    span = rows[baseline:last+1]
    window(span)
    if any(r["tick"] != i or any(r[k] != "inactive" for k in UNITS)
           for i, r in enumerate(span, baseline)):
        raise ValueError("Missing observation or overlapping camera job")
    before, during = span[:intervals+1], span[intervals+1:]
    result = compare(window(before), window(during))
    result.update(stage="identity-fit", baseline=window(before), candidate=window(during),
                  baseline_host=resources(before), candidate_host=resources(during))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    record = commands.add_parser("record")
    record.add_argument("--intervals", type=int, default=72)
    report = commands.add_parser("compare")
    report.add_argument("path", type=Path)
    report.add_argument("stage", choices=UNITS)
    report.add_argument("baseline", type=int)
    report.add_argument("candidate", type=int)
    report.add_argument("--intervals", type=int, default=12)
    fit = commands.add_parser("fit")
    fit.add_argument("path", type=Path)
    fit.add_argument("job", type=Path)
    fit.add_argument("--intervals", type=int, default=12)
    rehearsal = commands.add_parser("rehearsal")
    rehearsal.add_argument("path", type=Path)
    rehearsal.add_argument("start", type=datetime.fromisoformat)
    rehearsal.add_argument("end", type=datetime.fromisoformat)
    rehearsal.add_argument("--intervals", type=int, default=9)
    args = parser.parse_args()
    if not 1 <= args.intervals <= 1440:
        parser.error("Use 1–1440 five-second intervals")
    if args.action == "record":
        collect(args.intervals)
    else:
        samples = [json.loads(line) for line in args.path.read_text().splitlines()]
        if args.action == "rehearsal":
            result = rehearsal_pair(samples,args.start,args.end,args.intervals)
        elif args.action == "fit":
            result = fit_pair(samples, json.loads(args.job.read_text()), args.intervals)
        else:
            result = paired(samples, args.baseline, args.candidate, args.intervals, args.stage)
        print(json.dumps(result, indent=2))
