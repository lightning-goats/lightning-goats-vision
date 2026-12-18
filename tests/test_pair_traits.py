from io import BytesIO
import unittest
from pair_traits import FEATURES, measure, summarize


def sample(name, value, session="a"):
    return dict(label=name,day="one",split="train",session=session,captured_utc="now",
                **dict.fromkeys(FEATURES,value))


class PairTests(unittest.TestCase):
    def test_shared_images_only_and_tie(self):
        a,b = sample("Dexter",2),sample("Rowan",1)
        b["lower_pale"] = 2
        stats = summarize([a,b,sample("Rowan",7,"other")])
        self.assertEqual(stats["pairs"],1)
        self.assertEqual(stats["same_frame"]["lower_pale"]["equal"],1)
        self.assertEqual(stats["same_frame"]["tone"]["higher"],1)
        self.assertEqual(stats["medians"]["one"]["Rowan"]["tone"],4)
        self.assertIsNone(summarize([a])["same_frame"]["tone"]["median_delta"])

    def test_exclusions(self):
        row = sample("Rowan",1)
        for inputs in ([row,row], [row | {"split":"validation"}], [sample("Nova",2)]):
            with self.assertRaises(ValueError):
                summarize(inputs)

    def test_lower_patch_requires_dark_support_and_excludes_padding(self):
        try:
            from PIL import Image
            import numpy
        except ImportError:
            self.skipTest("Needs image environment")
        meta = dict(box=[8,8,72,72],crop_box=[0,0,80,80])
        def crop(color):
            image = Image.new("RGB",(80,80),"white")
            image.paste(color,(8,8,72,72))
            image.paste("white",(18,60,22,64))
            stream = BytesIO()
            image.save(stream,"PNG")
            return measure(stream.getvalue(),meta)
        self.assertEqual(crop((70,70,70))["lower_pale"],16)
        self.assertEqual(crop((70,70,70))["grey_share"],1)
        self.assertEqual(crop("white")["lower_pale"],0)
        self.assertEqual(crop("black")["tone"],0)
