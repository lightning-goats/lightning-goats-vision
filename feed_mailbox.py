"""Latest-only name metadata with a synchronous interruption boundary."""
import json
import threading
import time
import uuid

from overlay import real_packet, MAX_SNAPSHOT


class FeedMailbox:
    def __init__(self, *, simulated, clock=time):
        if type(simulated) is not bool:
            raise TypeError("Explicit simulation flag required")
        if not simulated and clock is not time:
            raise ValueError("Alternate clocks require simulation")
        self.clock = clock
        self.simulated = simulated
        self._condition = threading.Condition()
        self._version = 0
        self._origin = -1
        self._stamp = -1
        self._deadline = 0
        self._body = b""
        self._generation = None

    def version(self):
        with self._condition:
            return self._version

    def wait(self, version, timeout):
        with self._condition:
            return self._condition.wait_for(lambda: self._version != version, timeout)

    def notify(self):
        with self._condition:
            self._version += 1
            self._condition.notify_all()

    def reset(self):
        """Clear immediately and return a token for work started after this boundary."""
        with self._condition:
            now = self.clock.time_ns()//1_000_000
            self._generation = uuid.uuid4().hex
            self._origin = max(self._origin+1, self._stamp+1, now)
            self._stamp = self._origin
            self._seq = 0
            self._set([], [])
            return self._generation

    def publish(self, generation, frame_ms, tracks, reserved):
        with self._condition:
            now = self.clock.time_ns()//1_000_000
            if (generation is None or generation != self._generation or type(frame_ms) is not int
                    or not self._stamp < frame_ms <= now or now-frame_ms >= 650):
                return False
            self._seq += 1
            self._stamp = frame_ms
            self._set(tracks, reserved)
            return True

    def _set(self, tracks, reserved):
        packet = dict(version=1,epoch=self._generation,epoch_ms=self._origin,seq=self._seq,
                      frame_ms=self._stamp,expires_ms=self._stamp+650,simulated=False,
                      tracks=tracks,reserved=reserved)
        self._body = b""
        try:
            if not real_packet(packet):
                raise ValueError("Invalid overlay metadata")
            packet["simulated"] = self.simulated
            data = json.dumps(packet,allow_nan=False).encode()
            if len(data)>MAX_SNAPSHOT:
                raise ValueError("Oversized overlay metadata")
            remaining = self._stamp+650-self.clock.time_ns()//1_000_000
            self._deadline = self.clock.monotonic()+min(650,remaining)/1000
            self._body = data
        finally:
            self.notify()

    def read(self):
        with self._condition:
            now = self.clock.time_ns()//1_000_000
            if self.clock.monotonic() >= self._deadline or now >= self._stamp+650:
                self._body = b""
            return self._body if self._stamp <= now else b""
