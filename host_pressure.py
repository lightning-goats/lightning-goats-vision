"""Passive Dell CPU readings used to defer optional snapshot work."""

from pathlib import Path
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


def defer_reason(max_wait=5):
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
        if state["cpu_c"] >= state["critical_c"] - 8:
            cause = "CPU near thermal limit"
            quiet = 0
        elif state["throttle_total"] != previous["throttle_total"]:
            cause = "CPU throttling detected"
            quiet = 0
        else:
            quiet += 1
            if quiet >= 6:
                return None
        previous = state
    return cause


def obs_running():
    for path in Path("/proc").glob("[0-9]*/comm"):
        try:
            if path.read_text(errors="replace").strip() == "obs":
                return True
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            continue
    return False
