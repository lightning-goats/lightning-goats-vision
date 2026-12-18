from io import BytesIO
from unittest import TestCase

from coat_scale import features, rank


class ScaleTest(TestCase):
    def test_match_both_areas_and_keep_ties(self):
        a = dict(id="a",label="Dexter",split="train",day="day",manual=1,native_manual=1,
                 center=1,native_center=1,smaller_box=-1000,smaller_patch=-400)
        b = a | dict(id="b",label="Rowan",manual=0,smaller_box=-1500,smaller_patch=-600)
        c = b | dict(id="c",smaller_patch=-601)
        d = b | dict(id="d",smaller_box=-1501)
        e = b | dict(id="e",day="other")
        rows = rank([a,b,c,d,e])
        self.assertEqual(rows["other"]["all"]["pairs"],0)
        self.assertEqual(rows["day"]["visible"]["pairs"],3)
        similar = rows["day"]["similar"]
        self.assertEqual(similar["pairs"],1)
        self.assertEqual(similar["scores"]["manual"],dict(wins=1,ties=0))
        self.assertEqual(similar["scores"]["center"],dict(wins=0,ties=1))
        with self.assertRaises(ValueError):
            rank([a | dict(split="holdout")])

    def test_automatic_call_does_not_require_manual_patch(self):
        try:
            from PIL import Image
            import numpy
        except ImportError:
            self.skipTest("Image environment needed")
        im = Image.new("RGB",(96,96),"black")
        for i in range(0,24,2):
            im.paste("white",(i,0,i+1,24))
        b = BytesIO()
        im.save(b,"PNG")
        meta = dict(box=[12,12,84,84],crop_box=[0,0,96,96])
        auto = features(b.getvalue(),meta,None)
        self.assertEqual(auto,dict(center=0,native_center=0,smaller_box=-5184))
        manual = features(b.getvalue(),meta,[0,0,24,24])
        self.assertGreater(manual["native_manual"],0)
        self.assertEqual(manual["center"],auto["center"])
