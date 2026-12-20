import unittest

from training_views import summarize


class TrainingViewsTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=str(i),label=name,split="train",session=i,day=day,
                          related_group=i,captured_utc=str(i))
                     for i,(name,day) in enumerate([("Cosmo",1),("Cosmo",1),("Cosmo",2),("Rowan",2)])]
        self.tags = dict.fromkeys("0123","LUO")
        self.guesses = [dict(ridge=[n] if n else None) for n in ["Cosmo",None,"Nova","Cosmo"]]

    def result(self):
        return summarize(self.rows,self.tags,self.guesses,[(0,1,.9),(1,2,.89),(2,3,.99)])

    def test_linked_views(self):
        r = self.result()
        self.assertEqual(r["stats"]["Cosmo"]["groups"],1)
        self.assertEqual(r["stats"]["Cosmo"]["support"]["matched"],dict(total=3,correct=1,wrong=1))
        self.assertEqual(r["items"][0]["name"],"Rowan")
        self.assertEqual(r["items"][0]["other_days"],0)

    def test_related(self):
        self.rows[2]["related_group"] = 0
        matches = {x["id"]:x["other_days"] for x in self.result()["items"]}
        self.assertEqual(matches,{"0":0,"1":1,"2":1,"3":0})

    def test_invalid(self):
        self.tags["1"] = "LUZ"
        with self.assertRaises(ValueError):
            self.result()
        self.tags["1"] = "LUO"
        self.rows[1]["split"] = "holdout"
        with self.assertRaises(ValueError):
            self.result()
