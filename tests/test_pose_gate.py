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
            items[i]["pose_days"]=None if i%2==0 else 1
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

    def test_private_review_pairing(self):
        from pose_review import checked_scores
        from pose_gate import CONFIG
        item = dict(id="a",name="Dexter",call="Rowan",pose_days=None)
        p = dict(id="a",actual="Dexter",call="Rowan",clear=False,
                 scores=dict(size=.6,quality=.7,gradient=.8))
        gate = dict(predictions=[p],summary=summarize([p]),config=CONFIG)
        report = dict(items=[item])
        self.assertEqual(checked_scores(report,gate)[0]["scores"],p["scores"])
        item["pose_days"]=0
        with self.assertRaises(ValueError):
            checked_scores(report,gate)
        gate["predictions"].append(p)
        with self.assertRaises(ValueError):
            checked_scores(report,gate)

    def test_archive_only_allows_additions_outside_validation(self):
        from head_views import archived_subset
        from recurring_views import unchanged
        first = dict(id=1,split="train",revision=1)
        original = dict(samples=[first])
        added = dict(samples=[first,dict(id=2,split="train")])
        self.assertTrue(archived_subset(original,added))
        self.assertFalse(unchanged(original,added))
        for samples in ([],[first|dict(revision=2)],[first,dict(id=2,split="validation")]):
            self.assertFalse(archived_subset(original,dict(samples=samples)))
