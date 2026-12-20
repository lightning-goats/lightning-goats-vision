import unittest
from head_rank import balanced,rank,compare


class RankTests(unittest.TestCase):
    def test_photo_mass_and_direction(self):
        import numpy as np
        x=np.array([[2.,1.],[.1,1.],[.2,1.],[.4,1.]])
        y=np.array([.8,.1,.15,0])
        neg=np.array([[0.,0.]])
        data=[(x,y),(neg,np.zeros(1))]
        w,b=balanced(data)
        u,c=balanced([(x,y),(np.repeat(neg,50,axis=0),np.zeros(50))])
        np.testing.assert_allclose(w,u)
        self.assertAlmostEqual(b,c)
        self.assertEqual((x@rank(data,w)).argmax(),0)
        with self.assertRaises(ValueError):
            balanced(data[1:])

    def test_no_heldout_geometry_leakage(self):
        import numpy as np
        rows=[dict(id=i,session=i,related_group=i,split="train",day=i) for i in range(3)]
        v=np.arange(4.).reshape(4,1)
        boxes=np.tile([0,0,5,5],(4,1))
        data=[(boxes,v,np.array([.9,0,0,0])) for r in rows]
        a,_=compare(rows,[True]*3,data,lambda:None)
        data[0]=(boxes,v,np.array([0,0,0,.9]))
        b,_=compare(rows,[True]*3,data,lambda:None)
        self.assertEqual(a[0],b[0])
        self.assertNotEqual(a[1],b[1])
        rows[0]["split"]="validation"
        with self.assertRaises(ValueError):
            compare(rows,[True]*3,data,lambda:None)

    def test_missing_and_repeated_location(self):
        from rank_identity import locations
        from recognition import digest
        tags=dict(boxes={"x":None})
        loc=dict(location=dict(selection=digest(tags["boxes"])))
        rank=dict(source=digest(loc),cases=[dict(id="x",balanced=dict(box=[1,2,3,4]))])
        self.assertEqual(locations(tags,loc,rank,"balanced")["x"]["box"],[1,2,3,4])
        rank["cases"]*=2
        with self.assertRaises(ValueError):
            locations(tags,loc,rank,"balanced")
