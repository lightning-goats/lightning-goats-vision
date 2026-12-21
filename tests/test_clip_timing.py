from unittest import TestCase
from PIL import Image
from clip_timing import aligned
from boundary_motion import BoundaryMotion
from prepare_clip import pack
from sequence_preview import timeline


class TimingTests(TestCase):
    def test_realistic_jitter_preserves_source_timestamps(self):
        image=Image.new("RGB",(960,540),"gray")
        offsets=[5,0,5,0,5,3,39,3,41,5,0,5,0,5,0,5,0,39,3,38,3,38,3,38,3,39,3,39,5,3]
        times=[100+200*i+offset for i,offset in enumerate(offsets)]
        motion=BoundaryMotion()
        _,frames=pack(((ms,image) for ms in times),motion=motion)
        self.assertEqual(motion.count,30)
        self.assertEqual([f["ms"] for f in frames],times)
        rows=timeline(dict(size=[1280,720],frames=frames),[dict(ms=t,detections=[]) for t in times])
        self.assertEqual(rows[8][0],1741-times[0])

    def test_bounds(self):
        for i in range(30):
            for offset in (-2,-1,0,40,41,50,51,200):
                self.assertEqual(aligned(i,100+200*i+offset),-1<=offset<=50)
        self.assertFalse(aligned(0,100.0))
