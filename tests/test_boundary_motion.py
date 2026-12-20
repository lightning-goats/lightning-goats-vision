from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from PIL import Image
from boundary_motion import BoundaryMotion,replay
from test_clip_review import fixture


class MotionTest(TestCase):
    def check_frames(self,boxes):
        m=BoundaryMotion()
        for i,box in enumerate(boxes):
            im=Image.new("L",(960,540),50)
            if box:
                im.paste(220,box)
            m.observe(100+200*i,im)
        return m.events

    def test_sustained_and_coalesced(self):
        for side,box in (("left",(0,100,32,180)),("right",(928,100,960,180)),
                         ("top",(250,0,320,32)),("bottom",(250,510,320,540))):
            self.assertEqual(self.check_frames([None,box,None,box,None]),
                             [dict(kind="motion_"+side,frame=1,ms=300)])

    def test_clock_global_cut_and_single_difference(self):
        left=(0,100,32,180)
        for box in ((0,0,80,50),(0,0,960,540),(120,80,240,160)):
            self.assertEqual(self.check_frames([None,box,None]),[])
        self.assertEqual(self.check_frames([None,left,left]),[])

    def test_backfill_reproduces_packed_frames(self):
        with TemporaryDirectory() as d:
            store,key=fixture(Path(d))
            event_id,events=replay(store,key,lambda:None)
            self.assertFalse(events)
            with store.connect() as db:
                keys=[r[0] for r in db.execute("SELECT id FROM experiments WHERE id LIKE 'clip-motion-%'")]
                self.assertEqual(keys,[event_id])
                db.execute("UPDATE dataset_roles SET split='holdout' WHERE kind='day'")
            with self.assertRaises(ValueError):
                replay(store,key,lambda:None)
