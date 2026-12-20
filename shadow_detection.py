"""Bounded private CUDA consumer. No renderer, identities, image files or camera controls."""

import math
from statistics import median
import threading
import time

from feed_continuity import Continuity
from profile_trial import StopTrial
from tracking import Detection, Tracker, MAX_ANIMALS
from shadow_runtime import Policy
from vision_control import collection_allowed, OverlayGate


class Consumer:
    clock = time

    def __init__(self, feed, model_path, hz, *, track=False, geometry=False, visual_guard=False, near_freeze=False, on_reset=None):
        if hz not in (1, 2, 5):
            raise ValueError("Unsupported rate")
        if visual_guard and not track:
            raise ValueError("Visual guard requires tracking")
        if near_freeze and not visual_guard:
            raise ValueError("Near-freeze check requires visual guard")
        self.continuity = Continuity(near_freeze=near_freeze) if visual_guard else None
        self.on_reset = on_reset
        self.feed = feed
        self.path = model_path
        self.hz = hz
        self.ready = threading.Event()
        self.enabled = threading.Event()
        self.error = None
        self.checked = 0
        self.interval = 1 / hz
        self.last = 0
        self.records = []
        self.trace = None
        self.load_ms = None
        self.skipped = 0
        self.geometry = geometry
        self.tracker = Tracker() if track else None
        self.tick = 0
        self.previous_stamp = None
        self.until = 0
        self.gate = OverlayGate()
        self.policy = Policy()
        self.generation = 0
        self.last_result = None
        self.suspended_ticks = 0

    def invalidate(self):
        self.last_result = None
        if self.on_reset:
            self.on_reset()

    def check(self, now=None):
        if self.feed.stop.is_set() or self.feed.error or not collection_allowed() or not self.gate.allows_output():
            raise StopTrial("Detection stopped")
        # Read the heartbeat first so a concurrent refresh cannot appear to be in the future.
        checked = self.checked
        now = self.clock.monotonic() if now is None else now
        if not 0 <= now - checked <= 3.5:
            raise StopTrial("Stale broadcast telemetry")
        return now

    def on_tracks(self, stamp, policy, image, items, matches):
        """Optional synchronous replay hook. The anonymous reader emits no identities."""

    def process(self, detector):
        self.check()
        policy = self.policy
        if policy.generation != self.generation:
            self.tick += 1
            self.generation = policy.generation
            self.previous_stamp = None
            self.invalidate()
            if self.tracker:
                self.tracker.reset()
        if policy.suspended:
            self.suspended_ticks += 1
            return
        if not self.feed.latest:
            raise StopTrial("Missing video")
        stamp, seq, frame = self.feed.latest[0]
        start = self.clock.monotonic()
        if seq <= self.last or not 0 <= start-stamp <= .15:
            self.invalidate()
            if self.tracker:
                self.tracker.reset()
                self.tick += 1
                self.previous_stamp = None
            self.skipped += 1
            return
        gap = self.previous_stamp is not None and stamp-self.previous_stamp > 1.5/self.hz
        if gap:
            self.invalidate()
        self.last = seq
        # Compare thresholds on identical frames with a single model call.
        warnings = set() if self.tracker is not None else None
        image = frame.to_image()
        interruption = self.continuity.observe(image,self.tracker.previous_boxes) if self.continuity else None
        if interruption:
            self.invalidate()
            self.tracker.reset()
            candidates = []
        else:
            candidates = detector.detect(image, threshold=.20, warnings=warnings)
        boxes = [p for p in candidates if p.score >= .40]
        end = self.check()
        if not end >= start:
            raise StopTrial("Invalid detection clock")
        if policy.generation != self.policy.generation or self.policy.suspended:
            self.invalidate()
            return
        age = end-stamp
        record = {"frame": seq, "elapsed_ms": round((end-start)*1000, 2),
                  "age_ms": round(age*1000, 2), "expired": age >= .65,
                  "at_20": len(candidates) if age < .65 else 0,
                  "proposals": len(boxes) if age < .65 else 0}
        if self.tracker is not None:
            # A feed is never reused after a disconnect. Skip an update number
            # to reset motion if a pass expires or an observation was missed.
            if interruption:
                record["interruption"] = interruption
            self.tick += 2 if gap or interruption or record["expired"] else 1
            self.previous_stamp = stamp
            items = [] if record["expired"] else [Detection(p.box, composite=tuple(p.box) in warnings) for p in boxes]
            tracks = self.tracker.step("private", self.tick, items)
            record["tracks"] = [{"id": t.track, "blocked": t.obstructed} for t in tracks]
            if self.geometry:
                record["geometry"] = dict(tick=self.tick, truncated=len(candidates)>MAX_ANIMALS,
                    proposals=[] if record["expired"] else [
                        dict(box=tuple(p.box), score=float(p.score), warned=tuple(p.box) in warnings)
                        for p in candidates[:MAX_ANIMALS]])
        self.records.append(record)
        if not interruption and age < .65:
            self.last_result = (stamp, record, policy.generation)
            if self.tracker is not None:
                self.on_tracks(stamp, policy, image, items, tracks)
        if age >= .65:
            self.invalidate()
            self.interval = min(2., self.interval*2)
            if len(self.records) >= 2 and self.records[-2]["expired"]:
                raise StopTrial("Repeated late detection")

    def run(self):
        try:
            start = time.monotonic()
            from PIL import Image
            from detection import Detector
            detector = Detector(self.path, snapshot_guard=self.check)
            detector.detect(Image.new("RGB", (1280, 720)), threshold=.4)
            self.trace = detector.trace
            self.load_ms = round((time.monotonic()-start)*1000)
            self.ready.set()
            while not self.feed.stop.is_set() and not self.enabled.wait(.1):
                self.check()
            while self.enabled.is_set() and not self.feed.stop.is_set():
                start = time.monotonic()
                if start >= self.until:
                    break
                self.process(detector)
                pace = max(self.interval, (2 if self.policy.stage else 1)/self.hz)
                self.feed.stop.wait(max(0, pace-(time.monotonic()-start)))
        except Exception as error:
            if not self.feed.stop.is_set():
                self.error = str(error) if isinstance(error, StopTrial) else type(error).__name__
                self.feed.stop.set()

        finally:
            self.invalidate()
            if self.tracker:
                self.tracker.reset()

    def summary(self):
        ages = sorted(r["age_ms"] for r in self.records)
        return {"target_hz": self.hz, "suspended_ticks": self.suspended_ticks, "warmup_ms": self.load_ms, "trace": self.trace,
                "samples": len(ages), "stale_inputs": self.skipped,
                "expired": sum(r["expired"] for r in self.records),
                "frames_with_proposals": sum(r["proposals"] > 0 for r in self.records),
                "frames_at_20": sum(r["at_20"] > 0 for r in self.records),
                "tracking": self.tracker is not None, "visual_guard": self.continuity is not None,
                "near_freeze": bool(self.continuity and self.continuity.near_freeze),
                "interruptions": sum("interruption" in r for r in self.records),
                "median_ms": median(ages) if ages else None,
                "p95_ms": ages[math.ceil(.95*len(ages))-1] if ages else None}
