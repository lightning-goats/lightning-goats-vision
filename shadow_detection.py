"""Bounded private CUDA consumer. No renderer, identities, image files or camera controls."""

import math
import threading
import time

from profile_trial import StopTrial
from vision_control import collection_allowed


class Consumer:
    def __init__(self, feed, model_path, hz):
        if hz not in (1, 2, 5):
            raise ValueError("Unsupported rate")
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

    def check(self):
        if self.feed.stop.is_set() or self.feed.error or not collection_allowed():
            raise StopTrial("Detection stopped")
        if time.monotonic() - self.checked > 3.5:
            raise StopTrial("Stale broadcast telemetry")

    def process(self, detector):
        self.check()
        if not self.feed.latest:
            raise StopTrial("Missing video")
        stamp, seq, frame = self.feed.latest[0]
        start = time.monotonic()
        if seq <= self.last or start-stamp > .15:
            self.skipped += 1
            return
        self.last = seq
        boxes = detector.detect(frame.to_image(), threshold=.40)
        end = time.monotonic()
        age = end-stamp
        self.records.append({"frame": seq, "elapsed_ms": round((end-start)*1000, 2),
                             "age_ms": round(age*1000, 2), "expired": age > .65,
                             "proposals": len(boxes) if age <= .65 else 0})
        if age > .65:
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
                self.process(detector)
                self.feed.stop.wait(max(0, self.interval-(time.monotonic()-start)))
        except Exception as error:
            if not self.feed.stop.is_set():
                self.error = str(error) if isinstance(error, StopTrial) else type(error).__name__
                self.feed.stop.set()

    def summary(self):
        ages = sorted(r["age_ms"] for r in self.records)
        return {"target_hz": self.hz, "warmup_ms": self.load_ms, "trace": self.trace,
                "samples": len(ages), "stale_inputs": self.skipped,
                "expired": sum(r["expired"] for r in self.records),
                "frames_with_proposals": sum(r["proposals"] > 0 for r in self.records),
                "median_ms": ages[(len(ages)-1)//2] if ages else None,
                "p95_ms": ages[math.ceil(.95*len(ages))-1] if ages else None}
