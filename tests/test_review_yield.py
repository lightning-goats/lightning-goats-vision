import unittest
from review_yield import partition,priorities,NAMES


class ReviewYieldTests(unittest.TestCase):
    def test_no_shared_groups_or_reserved_days(self):
        rows=[dict(split="train",day=d,session=d,related_group=d) for d in range(3)]
        self.assertEqual(partition(rows,1,2),([0],[2]))
        for changes in (dict(split="validation"),dict(related_group=0),dict(session=1)):
            with self.assertRaises(ValueError):
                partition(rows[:2]+[rows[2]|changes],1,2)

    def test_hidden_selection(self):
        import numpy as np
        pool=np.array([[1,0,0,0,0],[0,1,0,0,0],[.7,.7,0,0,0],[.5,.4,.4,.4,.4]])
        args=(NAMES,np.eye(5),pool,[0,0,1,2])
        selected=priorities(*args,3)
        self.assertEqual(selected["balanced"],[0,2,3])
        self.assertEqual(selected["uncertain"][0],2)
        self.assertEqual(selected["diverse"][0],3)
        for order in selected.values():
            self.assertEqual(len({args[-1][i] for i in order}),3)
        with self.assertRaises(ValueError):
            priorities(*args,4)

    def test_paired_changes_and_mismatched_queries(self):
        from review_yield import DATES
        from yield_review import compare
        rows=[dict(split="train",day=d,session=(d,i),related_group=(d,i),label="Rowan",id=str((d,i)))
              for d in DATES for i in range(20)]
        trials=[]
        for day,later in zip(DATES[1:-1],DATES[2:]):
            _,test=partition(rows,day,later)
            available=[i for i,r in enumerate(rows) if r["day"]==day]
            for name in ["prior","all"]+[m+str(k) for m in ("balanced","uncertain","diverse") for k in (10,20)]:
                size=0 if name=="prior" else 20 if name=="all" else int(name[-2:])
                trials.append(dict(day=day,test_day=later,method=name,picks=available[:size],
                                   actual=["Rowan"]*20,test=test,calls=["Nova" if name=="diverse20" else None]*20))
        last=compare(rows,trials)[-1]
        self.assertEqual(last["reference"],"balanced20")
        self.assertEqual(last["wrong"],20)
        self.assertEqual(len(last["changes"]),20)
        trials[-1]["test"]=list(reversed(trials[-1]["test"]))
        with self.assertRaises(ValueError):
            compare(rows,trials)
