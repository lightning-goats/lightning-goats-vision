from importlib.util import find_spec
from io import BytesIO
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from coat_probe import describe, evaluate
from recognition import NAMES


@skipUnless(find_spec("numpy") and find_spec("PIL"),"Requires numerical image libraries")
class CoatTest(TestCase):
    def test_mirror_and_normalization(self):
        import numpy as np
        from PIL import Image
        pixels = np.random.default_rng(7).integers(0,256,(64,64,3),dtype=np.uint8)
        def features(data):
            out = BytesIO()
            Image.fromarray(data).save(out,format="PNG")
            return describe(out.getvalue())
        original,flip = features(pixels),features(pixels[:,::-1])
        for key in ("texture","color","combined"):
            np.testing.assert_allclose(original[key],flip[key])
            self.assertAlmostEqual(np.linalg.norm(original[key]),1)
        self.assertFalse(np.allclose(original["grid"],flip["grid"]))

    def test_excludes_same_day_and_counts_false_claims(self):
        import numpy as np
        rows = [dict(day=d,split="train",label=n) for d in (1,2) for n in NAMES]
        vectors = [dict(grid=np.eye(5)[(i+d)%5]) for d in (0,1) for i in range(5)]
        result = evaluate(rows,vectors,Mock())["grid"]["trials"][0]
        self.assertEqual((result["correct"],result["wrong"]), (0,10))
        for v in vectors:
            v["grid"] = np.ones(5)
        self.assertEqual(evaluate(rows,vectors,Mock())["grid"]["trials"][0]["abstained"],10)
        rows[0]["split"]="validation"
        with self.assertRaises(ValueError):
            evaluate(rows,vectors,Mock())
