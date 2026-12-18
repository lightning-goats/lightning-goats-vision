"""Dell admission checks for a small, CPU-only identity fit during a broadcast."""

from contextlib import contextmanager
import fcntl
import json
from datetime import datetime, UTC
import os
from pathlib import Path
import subprocess
import time

from broadcast_window import public_stats
from host_pressure import cpu_state, obs_running
from vision_control import OverlayGate


def constrained():
    """Verify effective job limits in the worker's own systemd cgroup."""
    try:
        line = next(row for row in Path("/proc/self/cgroup").read_text().splitlines()
                    if row.startswith("0::/"))
        folder = Path("/sys/fs/cgroup") / line[4:]
        quota, period = map(int, (folder / "cpu.max").read_text().split())
        memory = int((folder / "memory.max").read_text())
        return (0 < quota * 10 <= period <= 100000 and 0 < memory <= 256 * 1024**2
                and os.nice(0) >= 18)
    except (OSError, ValueError, StopIteration):
        return False


def timer_gap(*, lead_seconds=0):
    """Keep 90 seconds free for the fit, plus any preceding preparation."""
    if type(lead_seconds) is not int or lead_seconds < 0:
        return False
    units = {"lightning-goats-snapshots.timer", "lightning-goats-review-import.timer"}
    try:
        rows = json.loads(subprocess.check_output(
            ["systemctl", "--user", "list-timers", "--all", "--output=json", *sorted(units)],
            timeout=2, text=True))
        cutoff = time.time_ns() // 1000 + (90+lead_seconds)*1_000_000
        return (isinstance(rows, list) and len(rows) == len(units)
                and {r["unit"] for r in rows} == units
                and all(type(r["next"]) is int and r["next"] > cutoff for r in rows))
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return False


def healthy(report):
    if report["state"] != "streaming":
        return False
    age = (datetime.now(UTC) - datetime.fromisoformat(report["updated"])).total_seconds()
    return (0 <= age <= 7 and report["duration_s"] >= 60 and report["fps"] >= 29
            and report["render_ms"] < 16 and
            all(m["count"] == 0 for m in report["metrics"].values()))


class FitGuard:
    def __init__(self):
        self.gate = OverlayGate()
        self.deadline = time.monotonic() + 60
        self.previous = None
        self.next_check = 0.
        self.admitted = False
        self.path = Path(__file__).resolve().parent / "local/obs-counters.json"

    def reason(self):
        if not constrained():
            return "Missing fit resource limits"
        if not self.admitted:
            if not timer_gap():
                return "Camera timer gap unavailable or too short"
            self.admitted = True
        # Yield on transient heat. Stop on a bad broadcast sample or persistent heat.
        for attempt in range(17):
            if not self.gate.allows_output() or time.monotonic() >= self.deadline:
                return "Vision control changed or fit timed out"
            if time.monotonic() >= self.next_check:
                try:
                    workers = subprocess.check_output(
                        ["systemctl", "--user", "show", "--value", "-p", "ActiveState",
                         "lightning-goats-snapshots.service", "lightning-goats-review-import.service"],
                        timeout=2, text=True)
                except (OSError, subprocess.SubprocessError):
                    return "Worker status unavailable"
                if workers.split() != ["inactive", "inactive"]:
                    return "Scheduled camera work"
                self.next_check = time.monotonic() + 2
            if not healthy(public_stats(self.path)):
                return "OBS health unavailable or degraded"
            cpu = cpu_state()
            if not cpu or cpu["throttle_total"] is None:
                return "CPU monitoring unavailable"
            if cpu["cpu_c"] >= cpu["critical_c"]:
                print("Fit suspended at CPU critical temperature", flush=True)
            rise = self.previous is not None and cpu["throttle_total"] != self.previous
            self.previous = cpu["throttle_total"]
            if not rise and cpu["cpu_c"] < cpu["critical_c"] - 5:
                return None
            if attempt < 16:
                time.sleep(.5)
        return "Persistent CPU heat"


@contextmanager
def reserve_reader(folder):
    """Share reader_trial's nonblocking exclusive lock across guarded work."""
    try:
        lock = (folder / "reader.lock").open("a")
    except OSError:
        yield False
        return
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        yield True


@contextmanager
def diagnostic(guarded):
    gate = OverlayGate()
    guard = FitGuard() if guarded else None

    def check():
        if not gate.allows_output():
            raise SystemExit("Vision disabled")
        reason = guard.reason() if guard else ("OBS open" if obs_running() else None)
        if reason:
            raise SystemExit(reason)

    with reserve_reader(Path(__file__).resolve().parent / "local") as acquired:
        if not acquired:
            raise SystemExit("Reader or fit lock unavailable")
        check()
        yield check
