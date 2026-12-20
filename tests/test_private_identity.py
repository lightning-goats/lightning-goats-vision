from importlib.util import find_spec
import json
from types import SimpleNamespace
from unittest import TestCase,skipUnless
from unittest.mock import patch

from private_identity import PrivateConsumer
from profile_trial import StopTrial
from reader_trial import Feed
from shadow_runtime import Policy


@skipUnless(find_spec("numpy") and find_spec("PIL"),"Requires numerical image libraries")
class PrivateTests(TestCase):
    def setUp(self):
        self.now=10.
        self.enterContext(patch("time.monotonic",side_effect=lambda:self.now))
        self.enterContext(patch("time.time_ns",side_effect=lambda:round(self.now*1e9)))
        self.enterContext(patch("shadow_detection.collection_allowed",return_value=True))
        self.enterContext(patch("shadow_detection.OverlayGate.allows_output",return_value=True))
        self.feed=Feed()
        self.worker=PrivateConsumer(self.feed,lambda v,m:[dict(agreement=("Nova","ref",1.)) for _ in v])
        self.boxes=[(10,20,50,60)]

    def step(self,value):
        from PIL import Image
        self.now+=.2
        self.worker.checked=self.now
        image=Image.new("RGB",(160,90),(value,50,90))
        self.feed.accept(SimpleNamespace(to_image=lambda:image),self.now,self.feed.count*.2)
        self.worker.process(SimpleNamespace(detect=lambda *a,**kw:[
            SimpleNamespace(box=b,score=.9) for b in self.boxes]))
        return self.read()

    def read(self):
        raw=self.worker.mailbox.read()
        if not raw:
            return []
        packet=json.loads(raw)
        self.assertTrue(packet["simulated"])
        return [t["name"] for t in packet["tracks"]]

    def test_repeat_and_fresh_recovery(self):
        self.assertEqual([self.step(i) for i in (1,2,3,3,4,5,6)],
                         [[],[],["Nova"],[],[],[],["Nova"]])
        self.boxes.append((80,20,130,60))
        self.assertEqual(self.step(7),[])
        self.boxes=[(0,20,50,60)]
        for i in (8,9,10):
            self.assertEqual(self.step(i),[])

    def test_stale_result_or_governor_change(self):
        for i in (1,2,3):
            self.step(i)
        original=self.worker.classify
        def slow(v,m):
            self.now+=.66
            for delta in (.46,.26,.06):
                self.feed.accept(None,self.now-delta,self.feed.count*.2)
            return original(v,m)
        self.worker.classify=slow
        self.assertEqual(self.step(4),[])
        self.assertIsNone(self.worker.names)
        self.assertIsNone(self.worker.last_result)
        def suspend(v,m):
            self.worker.policy=Policy(3,"GPU heat",1)
            return original(v,m)
        self.worker.classify=suspend
        self.assertEqual(self.step(5),[])
        self.assertIsNone(self.worker.names)

    def test_failure_and_disable_clear_synchronously(self):
        for i in (1,2,3):
            self.step(i)
        self.worker.classify=lambda v,m:[]
        with self.assertRaises(ValueError):
            self.step(4)
        self.assertEqual(self.read(),[])
        self.feed.stop.set()
        with self.assertRaises(StopTrial):
            self.step(5)
        self.assertEqual(self.read(),[])

    def test_recorded_clock_never_used_for_real_packets(self):
        from feed_mailbox import FeedMailbox
        from private_replay import RecordedClock
        clock=RecordedClock()
        with self.assertRaises(ValueError):
            FeedMailbox(simulated=False,clock=clock)
        box=FeedMailbox(simulated=True,clock=clock)
        epoch=box.reset()
        clock.ms=100
        self.assertTrue(box.publish(epoch,100,[],[]))
        clock.ms=750
        self.assertEqual(box.read(),b"")

    def test_vector_matches_encoded_path(self):
        from PIL import Image
        import numpy as np
        from private_identity import vector,describe,thumbnail,MAX_IMAGE
        rng=np.random.default_rng(49)
        for h,w in ((123,145),(200,400),(300,400),(130,480)):
            crop=Image.fromarray(rng.integers(0,256,(h,w,3),dtype=np.uint8))
            np.testing.assert_array_equal(vector(crop),describe(thumbnail(crop,448,MAX_IMAGE))["combined"])

    def test_review_replay_restarts_after_missing_proposal(self):
        from private_replay import replay
        from PIL import Image
        from io import BytesIO
        inputs=[]
        images=[]
        for i in range(7):
            raw=BytesIO()
            Image.new("RGB",(960,540),(i*4,80,40)).save(raw,"JPEG")
            images.append(raw.getvalue())
            inputs.append(dict(ms=100+200*i,detections=[] if i==3 else [
                dict(box=[140,160,240,210],name="Cosmo")]))
        def sample(store,key,index,image):
            return images[index]
        def classify(v,m):
            return [dict(agreement=("Nova","ref",1.)) for _ in v]
        with patch("private_replay.frame",sample):
            rows=replay(None,"example",inputs,(1920,1080),classify,"agreement",lambda:None,True)
            staged=replay(None,"example",inputs,(1920,1080),classify,"agreement",lambda:None,True,True)
            self.assertEqual([r["names"] for r in rows],[r["names"] for r in staged])
            with self.assertRaises(ValueError):
                replay(None,"example",inputs*5,(1920,1080),classify,"agreement",lambda:None,True,True)
        self.assertEqual([r["names"] for r in rows],[[],[],["Nova"],[],[],[],["Nova"]])
        self.assertEqual(rows[0]["original"],["Cosmo"])
        self.assertFalse(any(r["gap"] for r in rows))
