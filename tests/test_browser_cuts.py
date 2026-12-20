import unittest

from browser_cuts import summarize


class CutSummaryTest(unittest.TestCase):
    def test_matched_trials(self):
        rows = [dict(width=w,height=h,offset_ms=i,mode=m,clear_ms=i+7)
                for w,h in [(500,432),(1920,1080)] for i in [0,35,70] for m in ["sample","wake"]]
        result = summarize(rows[::-1])
        self.assertEqual(len(result),4)
        self.assertEqual(result[-1],dict(width=1920,height=1080,mode="wake",
                                         minimum=7,median=42,maximum=77))
        for bad in (rows[:-1],rows[:-1]+[rows[1]],rows[:-1]+[rows[-1]|{"height":900}],
                    rows[:-1]+[rows[-1]|{"clear_ms":-1}]):
            with self.assertRaises(ValueError):
                summarize(bad)
