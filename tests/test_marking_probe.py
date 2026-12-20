from importlib.util import find_spec
from io import BytesIO
from unittest import TestCase, skipUnless

from marking_probe import pale_detail, spaced, summarize


class MarkingTest(TestCase):
    def test_hour_boundary_and_duplicate_stamps(self):
        self.assertEqual(spaced([3600,0,3599,0,7200],3600),3)
        self.assertEqual(spaced([],3600),0)

    def test_separate_vetoes(self):
        calls = [dict(actual="Cosmo",shown="Nova",days=1,separated=3,detail=4),
                 dict(actual="Nova",shown="Nova",days=2,separated=2,detail=5),
                 dict(actual="Newton",shown="Newton",days=1,separated=1,detail=0)]
        stats = summarize(calls)
        self.assertEqual(stats["baseline"]["Nova"],dict(correct=1,wrong=1))
        self.assertEqual(stats["pale"]["Nova"],dict(correct=1,wrong=0))
        self.assertEqual(stats["hour"]["Nova"],dict(correct=0,wrong=1))
        self.assertEqual(stats["two_days"]["Nova"],dict(correct=1,wrong=0))
        self.assertEqual(stats["pale"]["Newton"]["correct"],1)

    @skipUnless(find_spec("PIL") and find_spec("numpy"),"Image libraries required")
    def test_neutral_patch_and_bright_background(self):
        from PIL import Image
        def measure(base, spot):
            im = Image.new("RGB",(96,64),base)
            im.paste(spot,(20,20,24,24))
            out = BytesIO()
            im.save(out,format="PNG")
            return pale_detail(out.getvalue())
        self.assertEqual(measure("white","white"),0)
        self.assertEqual(measure("black","white"),16)
        self.assertEqual(measure("black","orange"),0)
