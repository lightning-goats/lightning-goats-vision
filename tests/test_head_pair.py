from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from head_pair import compare, direction, rank


@skipUnless(find_spec("numpy") and find_spec("PIL"), "Requires numerical image libraries")
class PairTest(TestCase):
    def test_profile_and_spatial_penalty(self):
        import numpy as np
        left, right = [0,0,24,24], [72,0,96,24]
        self.assertIsNone(direction(None,right,96))
        self.assertIsNone(direction(left,[3,30,27,54],96))
        self.assertFalse(direction(left,right,96))
        self.assertTrue(direction(right,left,96))
        scores = rank(np.array([left,right]),96,np.array([.81,.88]),np.array([.1,1.]))
        self.assertEqual(scores["baseline"].argmax(),1)
        for key in ("suppress","paired"):
            self.assertEqual(scores[key].argmax(),0)
            self.assertTrue((scores[key]<=scores["baseline"]).all())

    def test_rear_annotations_excluded_for_query_day(self):
        from PIL import Image
        images, heads, rumps, rows = {},{},{},[]
        for i in range(6):
            image = Image.new("L",(96,64),i*12)
            image.paste(180,(0,0,24,24))
            image.paste(110,(72,16,96,40))
            output = BytesIO()
            image.save(output,format="PNG")
            raw = output.getvalue()
            key = sha256(raw).hexdigest()
            images[key] = raw
            rows.append(dict(id=key,day=str(i//2),label="Nova",split="train"))
            heads[key] = [0,0,24,24] if i%2 else None
            rumps[key] = [72,16,96,40]
        def run():
            return compare(rows,heads,images.get,Mock(),rumps=rumps)
        first = run()
        self.assertEqual(first["summary"]["paired"]["profile"],3)
        rumps[rows[0]["id"]] = [0,40,24,64]
        second = run()
        self.assertEqual(first["models"]["0"],second["models"]["0"])
        self.assertNotEqual(first["models"]["1"],second["models"]["1"])
        for p,q in zip(first["predictions"],second["predictions"],strict=True):
            if p["id"] in (rows[0]["id"],rows[1]["id"]):
                self.assertEqual((p["box"],p["score"]),(q["box"],q["score"]))
        rumps.pop(rows[0]["id"])
        with self.assertRaises(ValueError):
            run()
