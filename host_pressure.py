"""Passive Dell CPU readings used to defer optional snapshot work."""

from datetime import datetime
import os
from pathlib import Path
import re
import time


def cpu_state():
    try:
        sensor = next(p.parent for p in Path("/sys/class/hwmon").glob("*/name")
                      if p.read_text().strip() == "coretemp")
        temperature = int((sensor / "temp1_input").read_text()) / 1000
        critical = int((sensor / "temp1_crit").read_text()) / 1000
        counters = [int(path.read_text()) for path in
                    Path("/sys/devices/system/cpu").glob("cpu*/thermal_throttle/*throttle_count")]
    except (OSError, StopIteration, ValueError):
        return None
    return {"cpu_c": temperature, "critical_c": critical, "throttle_total": sum(counters) if counters else None}


def defer_reason(max_wait=5, *, quiet_seconds=5, margin=8):
    """Require five quiet seconds before an unattended capture or inference batch."""
    initial = cpu_state()
    if not initial:
        return "CPU temperature unavailable"
    quiet = 0
    previous = initial
    cause = "CPU near thermal limit"
    for second in range(max_wait + 1):
        if second:
            time.sleep(1)
        state = cpu_state() if second else initial
        if not state:
            return "CPU temperature unavailable"
        if state["throttle_total"] is None:
            return "CPU throttle counters unavailable"
        if state["cpu_c"] >= state["critical_c"] - margin:
            cause = "CPU near thermal limit"
            quiet = 0
        elif state["throttle_total"] != previous["throttle_total"]:
            cause = "CPU throttling detected"
            quiet = 0
        else:
            quiet += 1
            if quiet >= quiet_seconds + 1:
                return None
        previous = state
    return cause


def obs_processes():
    for path in Path("/proc").glob("[0-9]*/comm"):
        try:
            if path.read_text(errors="replace").strip() == "obs":
                yield path.parent
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            continue


def obs_running():
    return next(obs_processes(), None) is not None


def stream_events(lines):
    """Read only status markers. A log cannot establish current stream health."""
    result = {"output": "unknown", "reconnects": 0}
    for line in lines:
        if not re.match(r"^\d\d:\d\d:\d\d\.\d{3}: ", line):
            continue
        if "==== Streaming Start " in line:
            output = "start logged"
        elif "==== Streaming Stop " in line:
            output = "stop logged"
        elif "Reconnecting in " in line and result["output"] != "stop logged":
            output = "reconnect logged"
            result["reconnects"] += 1
        elif ("Connection to " in line and "successful" in line
              and result["output"] == "reconnect logged"):
            output = "reconnected"
        else:
            continue
        result.update(output=output, event_time=line[:8])
    return result


def broadcast_state():
    """Report process presence separately from recent OBS output markers."""
    processes = list(obs_processes())
    result = {"running": bool(processes), "output": "unknown"}
    if len(processes) != 1:
        return result
    try:
        # Tie the dated log to the current OBS process. Ignore previous sessions.
        fields = (processes[0] / "stat").read_text().rsplit(")", 1)[1].split()
        boot = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                    if line.startswith("btime "))
        started = boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")
        folder = Path.home() / "snap/obs-studio/common/.config/obs-studio/logs"
        matches = []
        for path in folder.glob("????-??-?? ??-??-??.txt"):
            if path.is_symlink() or not path.is_file():
                continue
            stamp = datetime.strptime(path.stem, "%Y-%m-%d %H-%M-%S").timestamp()
            if -2 <= stamp-started <= 60:
                matches.append(path)
        if len(matches) == 1:
            with matches[0].open("rb") as source:
                data = source.read(512*1024 + 1)
            if len(data) <= 512*1024:
                result.update(stream_events(data.decode(errors="replace").splitlines()))
    except (OSError, ValueError, IndexError, StopIteration, OverflowError):
        pass
    return result
