import unittest
from tone_audit import compare


class ToneAuditTest(unittest.TestCase):
    def test_duplicate_cannot_replace_original(self):
        original = dict(box=[0,400,100,500], score=.4)
        stronger = dict(box=[35,400,135,500], score=.9)
        result = compare([original["box"]], [original], [stronger])
        self.assertEqual((result["hits"], result["unmatched"], result["lost"]), (1,0,[]))

    def test_cutoff_and_unmatched(self):
        a, b, c = [[x,400,x+30,500] for x in (0,50,100)]
        extras = [dict(box=a,score=.4), dict(box=b,score=.399), dict(box=c,score=.7)]
        result = compare([a,b], [], extras)
        self.assertEqual((result["gained"],result["lower_hits"],result["unmatched"]), ([0],1,1))
