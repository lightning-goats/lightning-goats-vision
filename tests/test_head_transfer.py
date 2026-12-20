import unittest
from head_transfer import cohorts,evaluate
from recognition import digest


class HeadTransfer(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id=i,session=i,related_group=i,day=i%2,label=name,split="train")
                   for i,name in enumerate(("Nova","Cosmo","Rowan","Newton"))]
        self.old=dict(boxes={2:[0,0,4,4],3:None})
        self.weights={i:dict(w=[1.],b=0.,v=[-1.]) for i in range(2)}
        self.models={i:digest(m) for i,m in self.weights.items()}

    def split(self):
        tags=dict(selection=digest(self.rows),previous=digest(self.old),boxes={0:None,1:None})
        return cohorts(self.rows,tags,self.old,self.models)

    def test_other_camera_date_excluded(self):
        self.rows[3]["day"]=9
        pair,other=self.split()
        self.assertEqual(len(pair),2)
        self.assertEqual(other,self.rows[2:3])

    def test_no_related_training_or_validation(self):
        for key,value in (("session",1),("related_group",1),("split","validation")):
            with self.subTest(key=key):
                before=self.rows[2][key]
                self.rows[2][key]=value
                with self.assertRaises(ValueError):
                    self.split()
                self.rows[2][key]=before

    def test_unclear_separate_and_weights_frozen(self):
        import numpy as np
        data=[(np.array([[1,1,3,3],[0,0,4,4]]),np.array([[0.],[1.]]),np.array([0.,.5]))]*2
        args=self.rows[2:],data,self.old["boxes"],self.weights,self.models,lambda:None
        stats=evaluate(*args)["summary"]
        self.assertEqual(stats["Rowan"]["balanced"],1)
        self.assertEqual(stats["Rowan"]["rank_disjoint"],1)
        self.assertEqual(stats["Newton"]["unclear"],1)
        self.assertNotIn("balanced",stats["Newton"])
        self.weights[1]["b"]=5.
        with self.assertRaises(ValueError):
            evaluate(*args)
