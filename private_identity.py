"""Isolated tracker-to-mailbox simulation. No camera, overlay server or public route."""
from hashlib import sha256
import math
import time

from coat_probe import coat_features,describe
from crop_queue import MAX_IMAGE
from feed_mailbox import FeedMailbox
from identity import EdgeGate,Observation
from recognition import NAMES
from regions import padded_box,thumbnail
from shadow_detection import Consumer
from tracking import MAX_ANIMALS
from visibility_audit import flags


def vector(crop):
    # A small RGB crop fits the existing PNG budget even when uncompressed.
    # Avoid encoding and decoding it in the per-frame path.
    if crop.mode!="RGB" or max(crop.size)>448 or crop.width*crop.height>80000:
        return describe(thumbnail(crop,448,MAX_IMAGE))["combined"]
    from PIL import Image
    import numpy as np
    w,h=crop.size
    inner=crop.crop((w//8,h//8,w-w//8,h-h//8))
    rgb=np.asarray(inner.resize((48,48),Image.Resampling.BOX),dtype=float)
    return coat_features(rgb)["combined"]


def luminance(image,box):
    from PIL import Image
    return image.crop(box).convert("L").resize((24,24),Image.Resampling.BOX).tobytes()


def same_picture(left,right):
    if not isinstance(left,bytes) or len(left)!=576:
        return left==right
    return sum(abs(a-b)>=15 for a,b in zip(left,right,strict=True))<4


def classify_frame(classify,image,boxes,rule,*,fresh=False):
    import numpy as np
    if not boxes:
        return [],[]
    if len(boxes)>MAX_ANIMALS:
        raise ValueError("Over capacity")
    geometry=[dict(frame_size=image.size,box=b,crop_box=padded_box(b,image.size,.06),
                   session="replay",captured_utc=0) for b in boxes]
    marks=flags(geometry)
    vectors=np.stack([vector(image.crop(r["crop_box"])) for r in geometry])
    votes=[p[rule][0] if p[rule] else None for p in classify(vectors,marks)]
    if fresh in ("luma","fixed"):
        return votes,[luminance(image,b) for b in boxes]
    return votes,[sha256(v.tobytes()).digest() for v in vectors] if fresh else []


class FreshGate(EdgeGate):
    """Repeated evidence can veto a duplicate name but cannot earn votes."""
    def __init__(self,names,size):
        super().__init__(names,size)
        self.recent={}
        self.repeated=set()

    def observe(self,matches,keys,*,image=None,boxes=None):
        prior=self.recent
        self.recent={}
        self.repeated=set()
        for i,(match,key) in enumerate(zip(matches,keys,strict=True)):
            old=() if match.new_track else prior.get(match.track,())
            if image is not None:
                repeated=any(same_picture(luminance(image,b),previous) for b,previous in old)
                key=(boxes[i],key)
            else:
                repeated=any(same_picture(key,k) for k in old)
            if repeated:
                self.repeated.add(match.track)
            self.recent[match.track]=(*old[-2:],key)

    def candidate(self,observation,*,claim=False):
        if not claim and observation.track in self.repeated:
            return None
        return super().candidate(observation,claim=claim)


class PrivateConsumer(Consumer):
    """Run a prepared classifier in the tracking worker on replay input only."""
    def __init__(self,feed,classify,*,rule="agreement",clock=time,near_freeze=False,fresh=False):
        if rule not in ("agreement","ridge","daily"):
            raise ValueError("Unsupported rule")
        self.fresh=fresh
        self.rule=rule
        self.classify=classify
        self.clock=clock
        self.mailbox=FeedMailbox(simulated=True,clock=clock)
        self.reset_names()
        super().__init__(feed,None,5,track=True,visual_guard=True,near_freeze=near_freeze,on_reset=self.reset_names)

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
            self.names=(FreshGate if self.fresh else EdgeGate)(NAMES,size)
        gate=self.names
        boxes=[item.box for item in items]
        votes,keys=classify_frame(self.classify,image,boxes,self.rule,fresh=self.fresh)
        if self.fresh:
            gate.observe(matches,keys,image=image if self.fresh=="fixed" else None,boxes=boxes)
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
