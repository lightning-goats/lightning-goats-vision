from io import BytesIO
from unittest import TestCase

import numpy as np
from PIL import Image, ImageOps

from pose_gate import features,replay,summarize


class PoseGateTest(TestCase):
    def test_image_reflection(self):
        def extract(im):
            f = BytesIO()
            im.save(f,format="PNG")
            return features(f.getvalue())
        im = Image.fromarray(np.random.default_rng(5).integers(0,256,(48,48),dtype=np.uint8))
        a,b = extract(im),extract(ImageOps.mirror(im))
        for key in a:
            np.testing.assert_allclose(a[key],b[key],atol=1e-10)

    def test_other_days_and_related_groups(self):
        rows = [dict(id=i,label="Dexter",day=i//4,session=i,related_group=i,split="train") for i in range(12)]
        items = [dict(id=i,name="Dexter",group=i,pose_days=None if i%2 else 0,call=None) for i in range(12)]
        vectors = [dict.fromkeys(("size","quality","gradient"),[float(i)]) for i in range(12)]
        items[4]["group"]=0
        rows[5]["related_group"]=1
        rows[6]["session"]=2
        def run():
            return replay(rows,items,vectors,lambda:None)
        pred,models=run()
        self.assertEqual(models[0]["gradient"]["n"],5)
        for i in range(7):
            items[i]["pose_days"]=None
        updated,new_models=run()
        self.assertEqual(new_models[0],models[0])
        self.assertEqual(updated[0]["scores"],pred[0]["scores"])
        rows[8]["split"]="holdout"
        with self.assertRaises(ValueError):
            run()

    def test_withholding(self):
        p=dict(actual="Dexter",call="Rowan",clear=False,scores=dict(size=.49,quality=.5,gradient=.4))
        result=summarize([p,dict(p,call=None),dict(p,actual="Rowan",clear=True)])
        self.assertEqual(result["baseline"]["wrong"],1)
        self.assertEqual(result["quality"]["rowan_correct"],1)
        self.assertEqual(result["gradient"]["wrong"],0)
        self.assertEqual(result["size"]["clear_removed"],1)
