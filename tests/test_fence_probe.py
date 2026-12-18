from io import BytesIO
from unittest import TestCase
from fence_probe import evaluate, periodicity


class FenceTest(TestCase):
    def test_repeated_edges_and_isolated_post(self):
        try:
            from PIL import Image
            import numpy
        except ImportError:
            self.skipTest("Image environment needed")
        def score(columns):
            im = Image.new("L",(96,60),40)
            for x in columns:
                im.paste(160,(x,0,x+2,60))
            raw = BytesIO()
            im.save(raw,"PNG")
            return periodicity(raw.getvalue())
        self.assertGreater(score(range(0,96,9)),.7)
        self.assertEqual(score([]),0)
        self.assertLess(score([48]),.35)

    def test_abstentions_retain_denominator(self):
        a = dict(label="Rowan",day="day",split="train",smaller_box=-1000,short_side=65,
                 masked=.2,periodicity=.35,native_center=.1)
        b = a | dict(label="Dexter",periodicity=.1,short_side=60,manual=.1,smaller_patch=-300)
        data = evaluate([a,b])
        self.assertEqual(data["periodicity"]["rejected_obscured"],1)
        self.assertEqual(data["short_side"]["rejected_visible"],1)
        for stage in data.values():
            group = stage["ordering"]["day"]["groups"]["all"]
            self.assertEqual((group["total"],group["usable"]),(1,0))
