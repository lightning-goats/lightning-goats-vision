from io import BytesIO
import unittest

from localized_traits import describe, digest, summary, verify


class LocalTraitsTest(unittest.TestCase):
    def test_reference_must_match_training_partition(self):
        def sample(letter,split,day):
            return dict(id=letter*64,label="Rowan",session=letter,related_group=letter,
                        split=split,day=day)
        a = sample("a","train","2026-12-15")
        b = sample("b","holdout","2026-12-20")
        manifest = dict(samples=[a,b],schema=1,synthetic=False,embedding_revision="one")
        v = manifest["dataset_version"] = digest(manifest)
        screen = dict(dataset_version=v,final=False,counts=dict(cross_split=0),repeated_training=[])
        baseline = dict(version=v,items=[a])
        regions = dict(version=v,items={a["id"]:{}},source=digest(baseline))
        self.assertEqual(verify(manifest,screen,baseline,regions),[a])
        with self.assertRaises(ValueError):
            verify(manifest,screen,baseline,regions | dict(items={b["id"]:{}}))
        with self.assertRaises(ValueError):
            verify(manifest,screen | dict(final=True),baseline,regions)
        stale = dict(version=v,items=[a | dict(label="Dexter")])
        with self.assertRaises(ValueError):
            verify(manifest,screen,stale,regions | dict(source=digest(stale)))

    def test_only_compare_same_visible_parts(self):
        a = dict(split="train",label="Dexter",session="x",day="one",captured_utc="now",
                 tone=45,grey_share=.1,torso_tone=73,torso_grey=.8,texture=.2)
        b = a | dict(label="Rowan",tone=55,torso_tone=63,foot_share=.1,lower_pale=10)
        hidden = {k:v for k,v in a.items() if k not in ("texture","torso_tone","torso_grey")}
        result = summary([a,b,hidden | dict(session="other")])["one"]
        self.assertEqual(result["tone"]["Dexter"]["n"],1)
        self.assertEqual(result["tone"]["paired"],{"Rowan":1})
        self.assertEqual(result["torso_tone"]["paired"],{"Dexter":1})
        self.assertIsNone(result["foot_share"]["Dexter"]["median"])
        self.assertEqual(result["foot_share"]["paired"],{})
        with self.assertRaises(ValueError):
            summary([b | dict(split="validation")])

    def test_patch_isolation_bounds_and_missing_foot(self):
        try:
            from PIL import Image
            import numpy
        except ImportError:
            self.skipTest("Image analysis environment required")
        image = Image.new("RGB",(64,64),(80,80,80))
        image.paste("white",(32,50,48,56))
        stream = BytesIO()
        image.save(stream,"PNG")
        raw = stream.getvalue()
        boxes = dict(torso=[0,0,32,32],foot=[32,32,48,64])
        values = describe(raw,boxes)
        self.assertEqual(values["texture"],0)
        self.assertEqual(values["torso_grey"],1)
        self.assertGreater(values["foot_share"],0)
        self.assertEqual(describe(raw,dict(torso=None,foot=None)),{})
        for invalid in ([0,0,15,30],[-1,0,32,32],[1,1,80,80]):
            with self.assertRaises(ValueError):
                describe(raw,boxes | dict(torso=invalid))
