from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from head_location import compare, fit, overlaps, windows


@skipUnless(find_spec("numpy") and find_spec("PIL"), "Requires numerical image libraries")
class LocationTest(TestCase):
    def scene(self, i):
        from PIL import Image
        out = BytesIO()
        image = Image.new("L", (96,64), i)
        image.paste(200, (0,0,24,24))
        image.save(out, format="PNG")
        return out.getvalue()

    def test_candidates_and_overlap(self):
        import numpy as np
        regions, location, patch = windows(self.scene(0))
        self.assertTrue((regions[:,:2]>=0).all())
        self.assertTrue((regions[:,2:]<=[96,64]).all())
        self.assertEqual(len(regions), len(location))
        self.assertEqual(patch.shape,(len(regions),72))
        self.assertTrue(np.isfinite(patch).all())
        self.assertEqual(overlaps(regions,[0,0,24,24],(96,64)).max(),1.)
        self.assertEqual(overlaps(regions,None,(96,64)).max(),0.)
        with self.assertRaises(ValueError):
            overlaps(regions,[0,0,97,2],(96,64))
        with self.assertRaises(ValueError):
            fit(patch,np.zeros(len(patch)))

    def test_query_annotations_cannot_affect_same_day_model_or_predictions(self):
        images, boxes, rows = {},{},[]
        for i in range(6):
            raw = self.scene(i)
            key = sha256(raw).hexdigest()
            images[key] = raw
            rows.append(dict(id=key,day=str(i//2),label="Nova",split="train"))
            boxes[key] = None if i%2 else [0,0,24,24]
        first = compare(rows,boxes,images.__getitem__,Mock())
        self.assertEqual(first["summary"]["mined"]["visible"],3)
        self.assertEqual(first["summary"]["combined"]["visible"],3)
        self.assertEqual(first["summary"]["combined"]["unclear"],3)
        boxes[rows[0]["id"]] = None
        second = compare(rows,boxes,images.__getitem__,Mock())
        self.assertEqual(first["models"]["0"],second["models"]["0"])
        self.assertNotEqual(first["models"]["1"],second["models"]["1"])
        def day_zero(report):
            return [(p["score"],p["box"]) for p in report["predictions"] if p["day"]=="0"]
        self.assertEqual(day_zero(first),day_zero(second))
        rows[0]["split"] = "holdout"
        with self.assertRaises(ValueError):
            compare(rows,boxes,images.__getitem__,Mock())
