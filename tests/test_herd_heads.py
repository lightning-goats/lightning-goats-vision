import unittest
from herd_heads import paired


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id=i,day=i,label="Dexter",split="train") for i in range(3)]
        self.boxes=[[1,2,3,4],[2,3,4,5],None]
        self.old=[dict(id=i,visible=i!=2,balanced=dict(iou=x),rank=dict(iou=.7))
                  for i,x in enumerate((.5,.499,0))]
        self.new=[dict(id=i,visible=i!=2,balanced=dict(iou=x),rank=dict(iou=.5))
                  for i,x in enumerate((.499,.5,0))]

    def test_pair_by_crop_and_exclude_unclear(self):
        cases,stats=paired(self.rows,self.boxes,self.old,self.new[::-1])
        self.assertEqual(cases[0]["before"]["id"],2)
        self.assertEqual(stats["Dexter"],dict(clear=2,unclear=1,balanced_before=1,
            balanced_after=1,balanced_lost=1,balanced_gained=1,rank_before=2,rank_after=2,
            rank_lost=0,rank_gained=0))

    def test_require_exact_same_training_queries(self):
        for batch in (self.new[1:],self.new[:2]+self.new[:1],self.new+[self.new[0]]):
            with self.assertRaises(ValueError):
                paired(self.rows,self.boxes,self.old,batch)
        self.rows[0]["split"]="validation"
        with self.assertRaises(ValueError):
            paired(self.rows,self.boxes,self.old,self.new)

    def test_visibility_cannot_change(self):
        self.old[2]["visible"]=True
        with self.assertRaises(ValueError):
            paired(self.rows,self.boxes,self.old,self.new)
