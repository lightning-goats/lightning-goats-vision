from io import BytesIO
from unittest import TestCase
from coat_mask import compare, measure


class CoatMaskTest(TestCase):
    def test_missing_comparisons_do_not_become_wins(self):
        a = dict(label="Dexter",split="train",day="one",native_center=1,smaller_box=-600,masked=0)
        b = a | dict(label="Rowan")
        c = a | dict(masked=None)
        stats = compare([a,b,c])["one"]
        self.assertEqual(stats["support"],[[1,2],[1,1]])
        group = stats["groups"]["similar_box"]
        self.assertEqual((group["total"],group["usable"]),(2,1))
        self.assertEqual(group["scores"]["masked"],[0,1])
        self.assertEqual(stats["groups"]["similar_both"]["total"],0)
        with self.assertRaises(ValueError):
            compare([b | dict(split="validation")])

    def test_reject_shadow_background_and_small_regions(self):
        try:
            from PIL import Image
            import numpy
        except ImportError:
            self.skipTest("Image environment needed")
        def score(color,size=64,striped=False):
            im = Image.new("RGB",(size,size),color)
            if striped:
                for x in range(size):
                    for y in range(size):
                        if (x+y)%2:
                            im.putpixel((x,y),(50,50,50))
            stream = BytesIO()
            im.save(stream,"PNG")
            return measure(stream.getvalue(),dict(box=[0,0,size,size],crop_box=[0,0,size,size]))
        for color in ("white","black","red"):
            self.assertIsNone(score(color))
        self.assertIsNone(score((60,60,60),16))
        self.assertEqual(score((60,60,60)),0)
        self.assertGreater(score((60,60,60),striped=True),0)
