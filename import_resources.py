"""Match bounded systemd accounting events to completed GPU snapshot reports."""

from datetime import datetime, UTC
import json
from pathlib import Path
import sqlite3
from statistics import median
import subprocess
from contextlib import closing


def gpu_runs(db):
    return [datetime.fromisoformat(time).timestamp() for time, in db.execute("""
        SELECT json_extract(report,'$.processed') FROM snapshot_runs
        WHERE json_extract(report,'$.backend')='cuda'
          AND json_extract(report,'$.provider_trace.convolutions.CUDAExecutionProvider')>0
          AND json_type(report,'$.processed')='text'
        ORDER BY rowid DESC LIMIT 256""")]


def match_costs(events, times):
    # Completion times are rounded down to seconds. Never assign ambiguous events.
    exits = [int(e["__REALTIME_TIMESTAMP"])/1e6 for e in events]
    matches = [[i for i,t in enumerate(times) if 0<=end-t<=5] for end in exits]
    rows = []
    for event,end,group in zip(events,exits,matches):
        if len(group)!=1 or sum(group[0] in other for other in matches)!=1:
            continue
        ram = int(event["MEMORY_PEAK"])
        cpu = int(event["CPU_USAGE_NSEC"])
        if not 0<ram<2**63 or not 0<cpu<2**63:
            raise ValueError("Invalid accounting counters")
        rows.append(dict(end=datetime.fromtimestamp(end,UTC).isoformat(),ram_mib=ram/2**20,
                         cpu_s=cpu/1e9))
    result = dict(accounting_records=len(events),matched=len(rows))
    if rows:
        result.update(first=min(r["end"] for r in rows),last=max(r["end"] for r in rows))
        for key in ("ram_mib","cpu_s"):
            values = [r[key] for r in rows]
            result[key] = dict(min=round(min(values),3),median=round(median(values),3),
                               max=round(max(values),3))
    return result


def recent():
    command = ["journalctl","--user","--boot","-u","lightning-goats-review-import.service",
               "MESSAGE_ID=ae8f7b866b0347b9af31fe1c80b127c0","-n","128","-o","json",
               "--output-fields=CPU_USAGE_NSEC,MEMORY_PEAK","--no-pager"]
    output = subprocess.check_output(command,text=True,timeout=10)
    return [json.loads(line) for line in output.splitlines() if line.strip()]


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    path = root/json.loads((root/"config.json").read_text())["database"]
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        print(json.dumps(match_costs(recent(),gpu_runs(db)),indent=2))
