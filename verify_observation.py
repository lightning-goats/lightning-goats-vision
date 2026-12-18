"""Verify a complete one-hour-plus OBS observation without reading the live stream."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path

from budget_report import LIMIT, analyze, evidence
from dashboard import ROOT, Store


def complete(data):
    if len(data)>LIMIT or not data.endswith(b"\n") or data.count(b"\n")!=733:
        raise ValueError("Need exactly 733 complete samples for the 61-minute observation")
    rows = [json.loads(line) for line in data.splitlines()]
    result = analyze(rows)
    start = datetime.fromisoformat(rows[0]["utc"])
    for i,row in enumerate(rows):
        offset = row["offset"]
        wall = (datetime.fromisoformat(row["utc"])-start).total_seconds()
        if (type(offset) not in (int,float) or not math.isfinite(offset)
                or abs(offset-5*i)>1 or abs(wall-5*i)>1):
            raise ValueError("Five-second schedule changed")
        if (type(row["fps"]) not in (int,float) or not 29.9<=row["fps"]<=30.1
                or type(row["render_ms"]) not in (int,float) or not math.isfinite(row["render_ms"])
                or row["render_ms"]<0):
            raise ValueError("Missing render measurements or unexpected frame rate")
    duration = result["observed"]["duration_s"]
    if abs(duration-3660)>1:
        raise ValueError("Incomplete OBS output duration")
    for item in result["observed"]["metrics"].values():
        if abs(item["total"]-30*duration)>30:
            raise ValueError("Unexpected total frames for 30 fps observation")
    return result | dict(sha256=sha256(data).hexdigest(), samples=len(rows),
                         max_render_ms=max(row["render_ms"] for row in rows),
                         max_tick_error_s=round(max(abs(r["offset"]-5*r["tick"]) for r in rows),3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    args = parser.parse_args()
    with args.path.open("rb") as handle:
        report=complete(handle.read(LIMIT+1))
    config=json.loads((ROOT/"config.json").read_text())
    store=Store(ROOT/config["database"],config)
    print(json.dumps(evidence(store,report),indent=2,allow_nan=False))
