"""Isolated tracker-to-mailbox simulation. No camera, overlay server or public route."""
import math
import time

from coat_probe import describe
from crop_queue import MAX_IMAGE
from feed_mailbox import FeedMailbox
from identity import EdgeGate,Observation
from recognition import NAMES
from regions import padded_box,thumbnail
from shadow_detection import Consumer
from tracking import MAX_ANIMALS
from visibility_audit import flags


def classify_frame(classify,image,boxes,rule):
    import numpy as np
    if not boxes:
        return []
    if len(boxes)>MAX_ANIMALS:
        raise ValueError("Over capacity")
    geometry=[dict(frame_size=image.size,box=b,crop_box=padded_box(b,image.size,.06),
                   session="replay",captured_utc=0) for b in boxes]
    marks=flags(geometry)
    vectors=np.stack([describe(thumbnail(image.crop(r["crop_box"]),448,MAX_IMAGE))["combined"]
                      for r in geometry])
    return [p[rule][0] if p[rule] else None for p in classify(vectors,marks)]


class PrivateConsumer(Consumer):
    """Run a prepared classifier in the tracking worker on replay input only."""
    def __init__(self,feed,classify,*,rule="agreement",clock=time):
        if rule not in ("agreement","ridge","daily"):
            raise ValueError("Unsupported rule")
        self.rule=rule
        self.classify=classify
        self.clock=clock
        self.mailbox=FeedMailbox(simulated=True,clock=clock)
        self.reset_names()
        super().__init__(feed,None,5,track=True,visual_guard=True,on_reset=self.reset_names)

    def reset_names(self):
        self.epoch=self.mailbox.reset()
        self.names=None

    def process(self,detector):
        try:
            super().process(detector)
        except Exception:
            self.invalidate()
            raise

    def on_tracks(self,stamp,policy,image,items,matches):
        epoch=self.epoch
        frame_ms=self.clock.time_ns()//1_000_000-math.ceil((self.clock.monotonic()-stamp)*1000)
        size=image.size
        if len(items)>MAX_ANIMALS or (self.names and self.names.size!=size):
            self.invalidate()
            return
        if self.names is None:
            self.names=EdgeGate(NAMES,size)
        gate=self.names
        boxes=[item.box for item in items]
        votes=classify_frame(self.classify,image,boxes,self.rule)
        observed=[Observation.from_match(m,{v:1.} if v else {},b)
                  for m,v,b in zip(matches,votes,boxes,strict=True)]
        shown=gate.update(epoch,self.tick,observed)
        w,h=size
        tracks=[dict(id=str(m.track),name=shown[m.track],box=[x/w,y/h,(r-x)/w,(b-y)/h])
                for m,(x,y,r,b) in zip(matches,boxes,strict=True) if m.track in shown]
        age=self.check()-stamp
        if (epoch!=self.epoch or policy.generation!=self.policy.generation or self.policy.suspended
                or not 0<=age<.65 or not self.mailbox.publish(epoch,frame_ms,tracks,[])):
            self.invalidate()
