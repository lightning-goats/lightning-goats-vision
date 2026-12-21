from unittest import TestCase
from replay_motion import motion


class ReplayMotionTest(TestCase):
    def test_motion_without_bridging_missing_names(self):
        def frame(x):
            return dict(detections=[dict(name="Nova",box=[x,100,x+100,200])])
        def draw(x):
            return dict(text=[["Nova",x,78]],tips=[[x+50,96]],status="Predicted")
        blank=dict(text=[],tips=[],status="")
        clip=dict(size=[960,540],frames=[frame(0),frame(3),dict(detections=[]),frame(100)])
        draws=[draw(0),draw(3),blank,draw(100)]
        data=motion(clip,draws)
        self.assertEqual(data["pairs"],1)
        self.assertEqual(data["movement"]["p95"],3)
        self.assertEqual(data["offset_change"]["p95"],0)
        draws[1]["text"][0][1]+=8
        self.assertEqual(motion(clip,draws)["offset_change"]["p95"],8)
        for pos,replacement in [(1,draw(4)),(2,draw(3)),(3,blank)]:
            with self.assertRaises(ValueError):
                motion(clip,draws[:pos]+[replacement]+draws[pos+1:])
        draws[3]=blank|dict(status="Some tags hidden")
        self.assertEqual(motion(clip,draws)["hidden"],1)
