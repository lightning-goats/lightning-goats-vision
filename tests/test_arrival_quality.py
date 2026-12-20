import unittest

from arrival_quality import analyze, rank


class ArrivalQualityTest(unittest.TestCase):
    def setUp(self):
        self.vectors = {k:(v,)*27 for k,v in zip("abcd",[.1,.3,.15,.4])}
        self.rows = [dict(id=k) for k in "abcd"]
        self.geometry = [dict(frame_size=[200,200],box=[5,5,45,45],crop_box=[5,5,45,45],
                              session=k,captured_utc="t") for k in "abcd"]
        self.details = [dict(ids=["a","b",k],appearance=[result]*2)
                        for k,result in (("c","wrong"),("d","correct"))]

    def replay(self):
        return analyze(self.details,self.rows,self.vectors,self.geometry,lambda:None)

    def test_group(self):
        result = self.replay()
        self.assertEqual(result["counts"]["pair"],{"wrong":1,"correct":1})
        self.assertEqual(result["counts"]["light_True"],{"wrong":1,"correct":1})
        self.assertEqual(result["counts"]["group_margin"],{"wrong":1})
        self.assertEqual(result["groups"][0]["winner"],"c")

    def test_tie(self):
        self.vectors["d"] = self.vectors["b"]
        self.assertEqual(rank("a",["b","d"],self.vectors),(None,0.))
        with self.assertRaises(ValueError):
            self.replay()

    def test_weak_winner(self):
        self.vectors["c"] = (.28,)*27
        self.assertEqual(self.replay()["counts"]["group_margin"],{"held":1})
