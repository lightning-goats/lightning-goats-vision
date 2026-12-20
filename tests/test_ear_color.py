import unittest
import numpy as np

from ear_color import chroma,compare


class EarColorTest(unittest.TestCase):
    def test_color(self):
        image = np.full((48,48,3),60.)
        image[:,:20,0] = 115
        hist = chroma(image)
        self.assertAlmostEqual(np.linalg.norm(hist),1.)
        np.testing.assert_array_equal(hist,chroma(image[:,::-1]))
        self.assertLess(hist@chroma(image[:,:,::-1]),.7)
        with self.assertRaises(ValueError):
            chroma(image[:30])

    def test_other_days(self):
        rows = [dict(id=i,day=day,session=i,related_group=g,split="train",label=name)
                for i,(name,day,g) in enumerate([("Cosmo",1,1),("Cosmo",2,1),("Rowan",1,2),
                                                ("Rowan",2,3),("Cosmo",3,4)])]
        refs = {i:dict(head=np.array([v])) for i,v in enumerate([1,1,1,.3,.5])}
        def replay(tags=None):
            return compare(rows,refs,{0:refs[0]},lambda:None,same_pose=tags)
        self.assertEqual(replay()["decisions"][0]["results"]["head"]["reference"],4)
        tags = ["LUO","LUO","LUO","RUS","LUS"]
        self.assertEqual(replay(tags)["total"],0)
        rows[1]["split"]="validation"
        with self.assertRaises(ValueError):
            replay()

    def test_unclear_queries_never_filtered_by_manual_visibility(self):
        from ear_color import visibility_audit
        choices = dict(whole=dict(name="Rowan",margin=.02),fused=dict(name="Cosmo",margin=.03))
        decisions = [dict(id=0,actual="Rowan",results=choices),dict(id=1,actual="Cosmo",results=choices)]
        def audit(boxes):
            return visibility_audit(decisions,boxes,[.8,.79])
        result = audit([None,[0,0,20,20]])
        self.assertEqual(result["all"],audit([[0,0,20,20],None])["all"])
        self.assertEqual(result["unclear"]["located"]["wrong"],1)
        self.assertEqual(result["clear"]["located"]["abstained"],1)
        self.assertEqual(result["all"]["agreement"]["abstained"],2)
        self.assertEqual(result["all"]["whole"]["abstained"],2)
        self.assertEqual(result["all"]["fused"]["correct"],1)

    def test_frozen_decisions_match_exact_visible_subset(self):
        from ear_color import combine_visibility
        rows = [dict(id=0,label="Nova"),dict(id=1,label="Newton")]
        boxes = [None,[0,0,10,10]]
        clear = [dict(id=1,actual="Newton")]
        unclear = [dict(id=0,actual="Nova")]
        self.assertEqual(combine_visibility(rows,boxes,clear,unclear),clear+unclear)
        for a,b in [(unclear,clear),(clear,[]),(clear,unclear*2),(clear,[dict(id=0,actual="Dexter")])]:
            with self.assertRaises(ValueError):
                combine_visibility(rows,boxes,a,b)
