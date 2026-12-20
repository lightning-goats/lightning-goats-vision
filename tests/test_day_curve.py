import unittest
from day_curve import NAMES, splits, summarize


class CurveTests(unittest.TestCase):
    def test_complete_training_only(self):
        rows=[dict(day=d,label=n,split="train",session=(d,n),related_group=(d,n))
              for d in range(4) for n in NAMES]
        rows.extend([dict(rows[0],session="safe",related_group="safe"),dict(rows[0],day=5),dict(rows[0],day=1),dict(rows[0],day=2,session="other")])
        folds=list(splits(rows))
        self.assertEqual(len(folds),28)
        for day,test,dates,fit,repeats in folds:
            self.assertNotIn(day,dates)
            self.assertEqual(repeats,1 if len(dates)==3 else 3)
            self.assertNotIn(5,{rows[i]["day"] for i in test+fit})
            for k in ("session","related_group"):
                self.assertFalse({rows[i][k] for i in test}&{rows[i][k] for i in fit})
        rows[0]["split"]="holdout"
        with self.assertRaises(ValueError):
            list(splits(rows))

    def test_errors_count_against_both_identities(self):
        trial=dict(dates=["a"],repeats=1,actual=["Rowan","Unknown","Nova","Nova"],
                   calls=["Nova","Nova",None,"Nova"])
        result=summarize([trial])[1]["goats"]
        self.assertEqual(result["Rowan"]["wrong_identity"],1)
        self.assertEqual(result["Nova"],dict(correct=1,false_calls=2,wrong_identity=0,support=2))

    def test_distinguish_persistent_misses_from_partial_hits(self):
        from curve_review import panels
        rows=[dict(id=str((d,n)),day=d,label=n,split="train",session=d,related_group=d)
              for d in range(3) for n in NAMES]
        trials=[]
        for day,test,dates,_,repeats in splits(rows):
            trials.append(dict(day=day,dates=dates,repeats=repeats,ids=[rows[i]["id"] for i in test],
                               actual=list(NAMES),calls=["Nova" if n=="Rowan" else None if n=="Cosmo"
                                                         or repeats==2 else n for n in NAMES]))
        p={x["name"]:x for x in panels(rows,trials)}
        self.assertEqual(p["Rowan"]["cases"][0]["errors"],3)
        self.assertEqual(p["Cosmo"]["cases"][0]["errors"],0)
        self.assertEqual(p["Nova"]["cases"],[])
        with self.assertRaises(ValueError):
            panels(rows,trials[:-1])
