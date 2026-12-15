"""Summarize uninterrupted OBS counter windows and filter dashboard fields."""

from datetime import datetime, UTC
import json
import math

from compare_broadcast import METRICS, measurement

COUNTERS = tuple(key for pair in METRICS.values() for key in pair)
STATES = ("unavailable", "disabled", "offline", "reconnecting", "warming up", "streaming")


def window(rows):
    if len(rows) < 2:
        raise ValueError("Need two counter samples")
    first, last = rows[0], rows[-1]
    for row in rows:
        if row["active"] is not True or row["reconnecting"] is not False:
            raise ValueError("Stream unavailable or reconnecting")
        if not first["settings_id"] or row["settings_id"] != first["settings_id"]:
            raise ValueError("Scene or video settings changed")
        if row.get("obs_start") != first.get("obs_start") or (
                "obs_start" in row and len(row["obs_start"]) != 1):
            raise ValueError("OBS process changed or unavailable")
        if any(type(row[k]) is not int or row[k] < 0 for k in (*COUNTERS, "duration_ms")):
            raise ValueError("Bad OBS counter")
    for a, b in zip(rows, rows[1:]):
        elapsed = (datetime.fromisoformat(b["utc"]) - datetime.fromisoformat(a["utc"])).total_seconds()
        delta = (b["duration_ms"] - a["duration_ms"]) / 1000
        if not (0 < elapsed <= 8 and delta > 0 and abs(delta-elapsed) <= 1):
            raise ValueError("Sampling discontinuity")
        if any(measurement({"start": a, "end": b}, *counters)["status"] != "measured"
               for counters in METRICS.values()):
            raise ValueError("Missing frames, reset or invalid counters")
    return {"settings_id": first["settings_id"],
            "duration_s": (last["duration_ms"] - first["duration_ms"]) / 1000,
            "start": {k: first[k] for k in COUNTERS}, "end": {k: last[k] for k in COUNTERS},
            "started_utc": first["utc"], "ended_utc": last["utc"]}


def latest(rows):
    last = rows[-1]
    state = "offline" if not last["active"] else "reconnecting" if last["reconnecting"] else "warming up"
    data = {"updated": last["utc"], "state": state}
    if state != "warming up":
        rows.clear()
        return data
    if len(rows) < 2:
        return data
    try:
        observed = window(list(rows))
    except ValueError:
        rows.clear()
        rows.append(last)
        return data
    data.update(state="streaming", duration_s=observed["duration_s"], fps=last["fps"],
                render_ms=last["render_ms"], metrics={})
    for name, counters in METRICS.items():
        metric = measurement(observed, *counters)
        data["metrics"][name] = {key: metric[key] for key in ("count", "total")}
    return data


def public_stats(path):
    """The HTTP service only reads numeric results. Never forward arbitrary records."""
    try:
        with path.open("rb") as src:
            raw = src.read(4097)
        if len(raw) > 4096:
            raise ValueError("Oversized summary")
        report = json.loads(raw)
        when = datetime.fromisoformat(report["updated"])
        if report["state"] not in STATES:
            raise ValueError("Unknown state")
        if not 0 <= (datetime.now(UTC)-when).total_seconds() <= 20:
            return {"state": "stale", "updated": when.isoformat()}
        result = {"state": report["state"], "updated": when.isoformat()}
        if report["state"] == "streaming":
            for name in ("duration_s", "fps", "render_ms"):
                value = report[name]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("Bad stream measurement")
                result[name] = round(value, 3)
            result["metrics"] = {}
            for name in METRICS:
                item = report["metrics"][name]
                count, total = item["count"], item["total"]
                if type(count) is not int or type(total) is not int or total <= 0 or not 0 <= count <= total:
                    raise ValueError("Invalid frame counts")
                result["metrics"][name] = {"count": count, "total": total}
        return result
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        return {"state": "unavailable"}
