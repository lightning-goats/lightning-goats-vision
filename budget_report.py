"""Read a bounded recording of existing OBS counters without opening any control channel."""

from datetime import UTC, datetime
import json
import math
from pathlib import Path
import re
import sqlite3

from broadcast_window import window
from compare_broadcast import compare, measurement, METRICS

UNITS = ("snapshots","review-import")
LIMIT = 4 * 1024**2
INTERVALS = 12


def summary(rows):
    observed = window(rows)
    metrics = {}
    for name,fields in METRICS.items():
        result = measurement(observed,*fields)
        metrics[name] = {key:result[key] for key in ("count","total")}
    counts = [row["cpu"]["throttle_total"] for row in rows]
    increasing = longest = idle_longest = None
    if None not in counts:
        if any(type(n) is not int or n<0 for n in counts) or any(a>b for a,b in zip(counts,counts[1:])):
            raise ValueError("Invalid thermal counters")
        increasing = sum(a<b for a,b in zip(counts,counts[1:]))
        longest = current = idle_longest = idle_run = 0
        for i,(a,b) in enumerate(zip(counts,counts[1:])):
            current = current+1 if a<b else 0
            longest = max(longest,current)
            quiet = all(rows[j][k]=="inactive" for j in (i,i+1) for k in UNITS)
            idle_run = idle_run+1 if quiet and a<b else 0
            idle_longest = max(idle_longest,idle_run)
    return dict(duration_s=observed["duration_s"],metrics=metrics,intervals=len(rows)-1,
                throttle_intervals=increasing,peak_cpu_c=max(r["cpu"]["cpu_c"] for r in rows),
                peak_gpu_c=max(r["gpu"]["gpu_c"] for r in rows),
                longest_rise=longest,longest_idle_rise=idle_longest,
                max_free_mib=max(r["gpu"]["free_mib"] for r in rows),
                min_free_mib=min(r["gpu"]["free_mib"] for r in rows))


def comparisons(rows):
    """Use fixed, disjoint one-minute pairs. Ignore incomplete or mixed worker activity."""
    pairs = []
    seen = {name:0 for name in UNITS}
    last_end = -1
    for i,row in enumerate(rows):
        for name in UNITS:
            if row[name]!="activating" or (i and rows[i-1][name]=="activating"):
                continue
            seen[name] += 1
            start = i-1
            base = start-INTERVALS-1
            end = start+INTERVALS
            if base<=last_end or end>=len(rows):
                continue
            before = rows[base:start]
            during = rows[start:end+1]
            if any(r[k]!="inactive" for r in before for k in UNITS):
                continue
            if any(r[k]!="inactive" for r in during for k in UNITS if k!=name):
                continue
            states = [r[name] for r in during]
            if (states[0]!="inactive" or states[-1]!="inactive"
                    or any(s not in ("inactive","activating") for s in states)
                    or "activating" in states[states.index("inactive",1):]):
                continue
            result = compare(window(before),window(during))
            pairs.append(dict(stage=name,start=datetime.fromisoformat(row["utc"]).isoformat(),
                              idle_before=datetime.fromisoformat(during[0]["utc"]).isoformat(),
                              idle_after=datetime.fromisoformat(during[states.index("inactive",1)]["utc"]).isoformat(),
                              before=summary(before),during=summary(during),
                              change_pp={k:v["change_percentage_points"] for k,v in result["metrics"].items()},
                              lag_target_met=all(v["within_initial_lag_target"] for k,v in
                                                 result["metrics"].items() if k!="network_drops")))
            last_end = end
    return seen,pairs


def analyze(rows):
    if not 2<=len(rows)<=1441:
        raise ValueError("Invalid series length")
    for i,row in enumerate(rows):
        if type(row["tick"]) is not int or row["tick"]!=i or not row.get("obs_start"):
            raise ValueError("Missing observation or process")
        if datetime.fromisoformat(row["utc"]).tzinfo is None:
            raise ValueError("Missing timezone")
        for value in (row["cpu"]["cpu_c"],row["gpu"]["gpu_c"],row["gpu"]["free_mib"]):
            if type(value) not in (float,int) or value<0 or not math.isfinite(value):
                raise ValueError("Bad resource sample")
    entire = summary(rows)
    seen,pairs = comparisons(rows)
    return dict(start=datetime.fromisoformat(rows[0]["utc"]).astimezone(UTC).isoformat(),
                end=datetime.fromisoformat(rows[-1]["utc"]).astimezone(UTC).isoformat(),
                observed=entire,activations=seen,pairs=pairs)


def stage_totals(pairs):
    """Pool raw counts for confirmed disjoint pairs. Preserve individual failures."""
    def pool(rows):
        thermal = [r["throttle_intervals"] for r in rows]
        return dict(duration_s=round(sum(r["duration_s"] for r in rows),3),
                    intervals=sum(r["intervals"] for r in rows),
                    throttle_intervals=None if None in thermal else sum(thermal),
                    metrics={key:{field:sum(r["metrics"][key][field] for r in rows)
                                  for field in ("count","total")} for key in METRICS})
    totals = []
    for stage in UNITS:
        selected = [p for p in pairs if p["stage"]==stage and p.get("corroborated") is True]
        if not selected:
            continue
        before = pool([p["before"] for p in selected])
        during = pool([p["during"] for p in selected])
        totals.append(dict(stage=stage,pairs=len(selected),before=before,during=during,
                           lag_exceeded=sum(not p["lag_target_met"] for p in selected),
                           max_free_drop_mib=max(max(0,p["before"]["max_free_mib"]-p["during"]["min_free_mib"])
                                                 for p in selected)))
    return totals


def evidence(store, result):
    """Corroborate activations by time only. No journal, image, or model access."""
    pairs = result.get("pairs",[])
    if not pairs:
        return result
    receipts,processed = set(),set()
    try:
        with store.connect() as db:
            for received,done,backend,convs in db.execute("""
                SELECT json_extract(report,'$.received'),json_extract(report,'$.processed'),
                       json_extract(report,'$.backend'),
                       json_extract(report,'$.provider_trace.convolutions.CUDAExecutionProvider')
                FROM snapshot_runs ORDER BY rowid DESC LIMIT 128"""):
                if received:
                    receipts.add(received)
                if done and backend=="cuda" and type(convs) is int and convs>0:
                    processed.add(done)
    except sqlite3.Error:
        pass
    try:
        with (store.path.parent/"instar-status.json").open("rb") as src:
            status = json.loads(src.read(8192))
        if status.get("state")=="received":
            receipts.add(status["received_utc"])
    except (OSError,ValueError,KeyError,TypeError,AttributeError,RecursionError):
        pass
    for pair in pairs:
        start = datetime.fromisoformat(pair["idle_before"])
        end = datetime.fromisoformat(pair["idle_after"])
        capture = pair["stage"]=="snapshots"
        matches = set()
        for stamp in receipts if capture else processed:
            try:
                t = datetime.fromisoformat(stamp)
                if start<=t<=end:
                    matches.add(t)
            except (ValueError,TypeError,OverflowError):
                continue
        pair["corroborated"] = len(matches)==1
    result["stages"] = stage_totals(pairs)
    return result


def latest_report(folder):
    try:
        path = max((p for p in folder.glob("obs-window-*.jsonl")
                    if re.fullmatch(r"obs-window-[0-9]{8}T[0-9]{6}Z\.jsonl",p.name)), default=None)
        if path is None:
            return {"state":"unavailable"}
        if path.is_symlink() or not path.is_file():
            raise ValueError("Invalid recording")
        with path.open("rb") as src:
            data = src.read(LIMIT+1)
        if len(data)>LIMIT:
            raise ValueError("Oversized recording")
        # The collector flushes each completed line. A concurrent write may be partial.
        if data.count(b"\n")>1441:
            raise ValueError("Too many samples")
        lines = data.split(b"\n")[:-1]
        if len(lines)<2:
            return {"state":"insufficient samples"}
        result = analyze([json.loads(line) for line in lines])
        age = (datetime.now(UTC)-datetime.fromisoformat(result["end"])).total_seconds()
        if age<0:
            raise ValueError("Invalid timestamp")
        return result | {"state":"recent" if age<=20 else "historical"}
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError,AttributeError):
        return {"state":"invalid or interrupted"}


if __name__=="__main__":
    print(json.dumps(latest_report(Path(__file__).resolve().parent/"local"),indent=2))
