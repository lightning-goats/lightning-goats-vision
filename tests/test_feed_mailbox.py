import json
import unittest
from unittest.mock import patch

from feed_mailbox import FeedMailbox

TAG = dict(id="1",name="Nova",box=[.4,.4,.1,.1])


class MailboxTest(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch("feed_mailbox.time.time_ns",return_value=1000000000))
        self.box = FeedMailbox(simulated=True)
        self.first = self.box.reset()

    def test_late_result_and_fresh_recovery(self):
        self.clock.return_value = 1100000000
        self.assertTrue(self.box.publish(self.first,1050,[TAG],[]))
        version = self.box.version()
        second = self.box.reset()
        self.assertTrue(self.box.wait(version,0))
        self.assertFalse(self.box.wait(self.box.version(),0))
        packet = json.loads(self.box.read())
        self.assertEqual(packet["tracks"],[])
        self.assertEqual(packet["seq"],0)
        self.assertEqual(packet["epoch"],second)
        self.clock.return_value = 1240000000
        self.assertFalse(self.box.publish(self.first,1200,[TAG],[]))
        self.assertFalse(self.box.publish(second,1100,[TAG],[]))
        self.assertEqual(json.loads(self.box.read()),packet)
        self.assertTrue(self.box.publish(second,1200,[TAG],[]))
        self.assertFalse(self.box.publish(second,1150,[TAG],[]))
        self.assertTrue(json.loads(self.box.read())["simulated"])
        self.clock.return_value = 1850000000
        self.assertFalse(self.box.read())

    def test_metadata_only(self):
        self.clock.return_value = 1800000000
        self.assertFalse(self.box.publish(self.first,1150,[TAG],[]))
        self.assertFalse(self.box.publish(self.first,1801,[TAG],[]))
        self.assertTrue(self.box.publish(self.first,1600,[TAG],[]))
        with self.assertRaises(ValueError):
            self.box.publish(self.first,1700,[TAG|{"photo":"private"}],[])
        self.assertFalse(self.box.read())

    def test_restart_clock_order(self):
        self.clock.return_value = 999000000
        second = self.box.reset()
        self.assertFalse(self.box.read())
        self.clock.return_value = 1001000000
        self.assertEqual(json.loads(self.box.read())["epoch_ms"],1001)
        self.assertFalse(self.box.publish(second,1001,[TAG],[]))

    def test_consumer_repeat_stale_and_gap(self):
        from PIL import Image
        from types import SimpleNamespace
        from reader_trial import Feed
        from shadow_detection import Consumer
        from shadow_replay import replay
        feed = Feed()
        self.enterContext(patch("feed_mailbox.time.monotonic",return_value=1.25))
        events = []
        worker = Consumer(feed,None,5,track=True,geometry=True,visual_guard=True,
                          on_reset=lambda:events.append(self.box.reset()))
        frame = Image.new("RGB",(640,360),"grey")
        detector = SimpleNamespace(detect=lambda *a,**kw:[SimpleNamespace(box=(0,0,110,80),score=.9)])
        def step(t, fresh=True):
            worker.checked = t
            self.clock.return_value = int(t*1e9)
            if fresh:
                feed.accept(SimpleNamespace(to_image=lambda:frame),t,t-1)
            with patch("shadow_detection.time.monotonic",return_value=t):
                worker.process(detector)
        with patch("shadow_detection.collection_allowed",return_value=True), \
                patch.object(worker.gate,"allows_output",return_value=True):
            step(1.05)
            self.assertTrue(self.box.publish(self.first,1040,[TAG],[]))
            step(1.25)
            self.assertEqual(worker.records[-1]["interruption"],"repeat")
            self.assertEqual(json.loads(self.box.read())["tracks"],[])
            self.assertFalse(self.box.publish(self.first,1250,[TAG],[]))
            frame.paste("white",(80,80,130,150))
            step(1.45)
            step(1.55,False)
            self.assertIsNone(worker.last_result)
            frame.paste("white",(180,80,230,150))
            step(1.65)
            frame.paste("white",(280,80,330,150))
            step(2.05)
        self.assertEqual(len(events),3)
        self.assertEqual([r["tracks"][0]["id"] for r in worker.records if r["tracks"]],[1,2,3,4])
        replay(worker.records)

    def test_wall_clock_stall_cannot_revive_old_names(self):
        self.clock.return_value = 1100000000
        with patch("feed_mailbox.time.monotonic",return_value=42) as mono:
            self.assertTrue(self.box.publish(self.first,1050,[TAG],[]))
            self.assertTrue(self.box.read())
            mono.return_value = 42.61
            self.assertFalse(self.box.read())
            mono.return_value = 42.1
            self.assertFalse(self.box.read())
