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
