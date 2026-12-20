from unittest import TestCase
from ear_support import center,support


class EarSupportTest(TestCase):
    def test_positions(self):
        self.assertEqual(center(dict(frame_size=[1280,720],box=[0,0,640,360])),(.25,.25))
        with self.assertRaises(ValueError):
            center(dict(frame_size=[100,100],box=[0,0,101,101]))

    def test_independent_reference(self):
        choice = dict(reference=0,name="Rowan",margin=.1)
        def evaluate(second=.75,position=.3,other=.7):
            votes = [(.9,1,"Rowan"),(.88,1,"Rowan"),(.8,1,"Dexter"),
                     (second,2,"Rowan"),(other,2,"Nova"),(.79,3,"Rowan")]
            ranked = sorted(((v,dict(id=i,day=d,label=n)) for i,(v,d,n) in enumerate(votes)),
                            key=lambda x:-x[0])
            return support(ranked,choice,[(0,0),(1,1),(0,0),(position,0),(0,0),(1,1)])
        self.assertTrue(evaluate()["place"])
        self.assertFalse(evaluate()["strict"])
        self.assertTrue(evaluate(.81)["strict"])
        self.assertTrue(evaluate(position=.1)["day"])
        self.assertFalse(evaluate(position=.1)["place"])
        self.assertFalse(evaluate(other=.75)["day"])
        self.assertFalse(evaluate(other=.76)["day"])
        choice["reference"]=1
        with self.assertRaises(ValueError):
            evaluate()
