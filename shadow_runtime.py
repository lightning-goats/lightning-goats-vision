"""Pacing and bounded status for private experiments. No renderer or OBS control."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

STATUS = Path(__file__).resolve().parent / "local/shadow-status.json"
MODES = ("sampling", "reduced rate", "capture paused", "suspended")
REASONS = ("GPU heat", "GPU memory", "GPU load", "encoder load", "CPU heat", "stable", "recovering")
PHASES = ("baseline", "model load", "warmup", "decoder only", "recovery", "reconnect wait")
RECOVERY = 20.


@dataclass(frozen=True)
class Policy:
    stage: int = 0
    reason: str = "stable"
    generation: int = 0

    @property
    def suspended(self):
        return self.stage == 3


class Governor:
    """Escalate on two-second observations. Hard stops are handled first by the reader."""
    def __init__(self):
        self.policy = Policy()
        self.healthy_since = None
        self.last = None

    def observe(self, now, row):
        gpu, cpu = row["gpu"], row["cpu"]
        if not all(math.isfinite(x) for x in (now, gpu["gpu_c"], gpu["free_mib"], gpu["busy_pct"],
                                               gpu["encoder_pct"], cpu["cpu_c"], cpu["critical_c"])):
            raise ValueError("Invalid monitoring sample")
        if self.last is not None and (now <= self.last or now-self.last > 3.5):
            raise ValueError("Discontinuous monitoring")
        self.last = now
        warnings = (gpu["gpu_c"] >= 78, gpu["free_mib"] < 2600, gpu["busy_pct"] >= 30,
                    gpu["encoder_pct"] >= 40, cpu["cpu_c"] >= cpu["critical_c"]-2)
        reason = next((name for warn, name in zip(warnings, REASONS) if warn), None)
        stage = self.policy.stage
        generation = self.policy.generation
        if reason:
            self.healthy_since = None
            if stage == 2:
                generation += 1
            self.policy = Policy(min(3, stage+1), reason, generation)
        elif stage:
            if self.healthy_since is None:
                self.healthy_since = now
            if now-self.healthy_since >= RECOVERY:
                self.healthy_since = now
                stage -= 1
            self.policy = Policy(stage, "recovering" if stage else "stable", generation)
        return self.policy


def publish(policy=None, consumer=None, path=None, *, phase="idle"):
    from instar import save
    data = {"updated": time.time(), "mode": phase}
    if policy is not None:
        data.update(mode=MODES[policy.stage], reason=policy.reason,
                    target_hz=consumer.hz, samples=len(consumer.records))
        result = consumer.last_result
        if result and not policy.suspended:
            stamp, last, generation = result
            age = time.monotonic()-stamp
            if generation == policy.generation and not last["expired"] and 0 <= age < .65:
                data.update(proposals=last["proposals"], frame_age_ms=math.ceil(age*1000))
    save(path or STATUS, json.dumps(data).encode())


def read(path=None, now=None):
    try:
        with (path or STATUS).open("rb") as file:
            raw = file.read(1025)
        if len(raw) > 1024:
            raise ValueError
        data = json.loads(raw)
        if type(data["updated"]) not in (float, int) or not math.isfinite(data["updated"]):
            raise ValueError
        if data["mode"] == "idle":
            return {"mode": "idle"}
        age = (time.time() if now is None else now)-data["updated"]
        if not 0 <= age <= 5:
            return {"mode": "stale"}
        if data["mode"] in PHASES:
            return {"mode": data["mode"]}
        if data["mode"] not in MODES or data["reason"] not in REASONS:
            raise ValueError
        if not all(type(data[k]) is int and 0 <= data[k] <= 1000000 for k in ("samples","target_hz")):
            raise ValueError
        result = {k: data[k] for k in ("mode", "reason", "target_hz", "samples")}
        if "frame_age_ms" in data and result["mode"] != "suspended":
            if type(data["frame_age_ms"]) is not int or data["frame_age_ms"] < 0:
                raise ValueError
            ms = data["frame_age_ms"] + math.ceil(age * 1000)
            if 0 <= ms < 650 and type(data["proposals"]) is int and 0 <= data["proposals"] <= 10000:
                result.update(frame_age_ms=ms, proposals=data["proposals"])
        return result
    except FileNotFoundError:
        return {"mode": "idle"}
    except (TypeError, KeyError, ValueError, OSError, OverflowError):
        return {"mode": "unavailable"}


def pause_optional():
    return read()["mode"] in ("capture paused", "suspended", "unavailable")
