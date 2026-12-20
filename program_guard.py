"""One-shot program scene interlock for a real overlay producer."""
from hashlib import sha256
import threading
import time
from uuid import UUID

import obs_stats


def fingerprint(scene):
    return sha256(UUID(scene).bytes).hexdigest()


class ProgramGuard:
    def __init__(self, pin):
        self.pin = pin
        self.closed = threading.Event()
        self.armed_ms = None
        self.deadline = 0.

    def allows(self, frame_ms):
        return (self.armed_ms is not None and type(frame_ms) is int
                and self.armed_ms < frame_ms <= time.time_ns() // 1_000_000
                and time.monotonic() < self.deadline and not self.closed.is_set())

    def monitor(self, ws):
        try:
            while not self.closed.is_set():
                start = time.monotonic()
                scene = obs_stats.read(ws, "GetCurrentProgramScene")
                now = time.monotonic()
                if (fingerprint(scene["sceneUuid"]) != self.pin or now-start >= .25
                        or (self.armed_ms is not None and now >= self.deadline)):
                    return
                if self.armed_ms is None:
                    self.armed_ms = time.time_ns() // 1_000_000
                self.deadline = start + .75
                try:
                    # Any config, scene or transition event invalidates this session.
                    # An event interleaved with a read also fails its response check.
                    ws.recv(timeout=.5)
                    return
                except TimeoutError:
                    continue
        finally:
            self.closed.set()

    def run(self):
        try:
            with obs_stats.connection(scene_events=True) as ws:
                self.monitor(ws)
        except Exception:
            # Never log authentication data or private scene metadata.
            self.closed.set()
        print("Program guard closed. Check OBS and restart the overlay to rearm.", flush=True)

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()
