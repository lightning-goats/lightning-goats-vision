from importlib.util import find_spec
from unittest import TestCase,skipUnless
from unittest.mock import patch
from PIL import Image
from paired_motion import STEPS,border,evaluate,scene
from regions import padded_box


def fixture():
    pair=[]
    for name,base in (("Nova",40),("Newton",210)):
        im=Image.new("RGB",(112,112),(base,)*3)
        for i in range(7,105,14):
            im.paste("gray",(i,5,i+5,105))
        pair.append((name,im))
    return pair


class PairTests(TestCase):
    def test_exact_extraction(self):
        pair=fixture()
        self.assertEqual(border(112),6)
        for i in range(len(STEPS)):
            frame,boxes=scene(pair,i)
            for b,(_,crop) in zip(boxes,pair,strict=True):
                self.assertEqual(frame.crop(padded_box(b,frame.size,.06)).tobytes(),crop.tobytes())

    @skipUnless(find_spec("numpy"),"Requires numerical image library")
    def test_stationary_target_is_independent_of_neighbor_and_order(self):
        from private_identity import vector
        import numpy as np
        pair=fixture()
        data=np.stack([vector(im) for _,im in pair])
        def classify(vectors,marks):
            return [dict(ridge=(pair[np.argmin(np.linalg.norm(data-v,axis=1))][0],"test",1.))
                    for v in vectors]
        with patch("shadow_detection.collection_allowed",return_value=True), \
                patch("shadow_detection.OverlayGate.allows_output",return_value=True):
            rows=evaluate(pair,classify,lambda:None)
        self.assertTrue(all(r["global"]==["Nova","Newton"] for r in rows[2:]))
        self.assertTrue(all(r["local"][1]=="Newton" for r in rows[2:]))
        self.assertTrue(all(r["local"][0] is None for r in rows[4:8]))
        self.assertEqual(rows[-1]["local"],["Nova","Newton"])

    def test_accounting_checks_names_and_folds(self):
        from motion_review import paired,NAMES
        def report(n,other):
            rows=[dict(step=step,local=[None,other],**{"global":[n,other]}) for step in STEPS]
            return dict(day="train",source="s",model="m",names=[n,other],frames=rows,ids=[n,other])
        data=[report(n,NAMES[i-1]) for i,n in enumerate(NAMES)]
        rows=paired(data)["targets"][NAMES[0]]["calls"]
        self.assertEqual(rows["local"][2],["clear","correct"])
        with self.assertRaises(ValueError):
            paired(data[:-1])
        with self.assertRaises(ValueError):
            paired(data+[data[0]])
        data[0]["model"]="changed"
        with self.assertRaises(ValueError):
            paired(data)
