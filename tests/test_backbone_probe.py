from hashlib import sha256
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from backbone_probe import BATCH, EDGE, batch, descriptors


@skipUnless(find_spec("numpy") and find_spec("PIL"),"Image and array dependencies needed")
class FrozenFeatures(TestCase):
    def test_reject_other_splits_before_read(self):
        read = Mock()
        for split in ("validation","holdout"):
            with self.assertRaises(ValueError):
                batch([dict(split="train"),dict(split=split)],read)
        read.assert_not_called()
        with self.assertRaisesRegex(ValueError,"changed"):
            batch([dict(split="train",id="wrong")],lambda _: b"changed")

    def test_rgb_scaling_and_padding(self):
        from recognition_demo import png
        import numpy as np
        raw = png((255,0,128))
        pixels = batch([dict(split="train",id=sha256(raw).hexdigest())],lambda _:raw)
        self.assertEqual(pixels.shape,(BATCH,3,EDGE,EDGE))
        self.assertFalse(pixels[1:].any())
        np.testing.assert_allclose(pixels[0,:,0,0],[1.,0.,128/255])

    def test_pooling_excludes_padding_and_weights_layers_equally(self):
        import numpy as np
        maps = [np.ones((BATCH,n,1,1),np.float32) for n in (2,3,4)]
        for x in maps:
            x[1:] = 0
        row, = descriptors(maps,1)
        self.assertEqual(len(row["combined"]),9)
        for layer in ("4","6","8","combined"):
            self.assertAlmostEqual(np.linalg.norm(row[layer]),1.,places=6)
        for val in (0,float("nan"),float("inf")):
            maps[0][0] = val
            with self.assertRaises(ValueError):
                descriptors(maps,1)
        with self.assertRaises(ValueError):
            descriptors(maps[:2],1)

    def test_fusion_rejects_disagreement_and_compares_identical_inputs(self):
        from unittest.mock import patch
        from backbone_probe import fusion
        from recognition import NAMES
        import numpy as np
        rows = [dict(day=d,session=str(d),split="train",label=n,id=sha256(bytes([d,i])).hexdigest())
                for d in (0,1) for i,n in enumerate(NAMES)]
        images = {s["id"]:bytes([s["day"],NAMES.index(s["label"])]) for s in rows}
        vectors = [dict(combined=np.eye(5)[(i+s["day"])%5]) for i,s in enumerate(rows)]
        with patch("backbone_probe.describe",side_effect=lambda raw:dict(combined=np.eye(5)[raw[1]])):
            result = fusion(rows,vectors,images.get,lambda: None)
        self.assertEqual(result["components"][0]["nearest"][3]["correct"],10)
        self.assertEqual(result["components"][1]["nearest"][3]["wrong"],10)
        self.assertEqual(sum(row["Abstain"] for row in result["agreement"]["0"].values()),10)
        self.assertEqual(result["scores"]["combined"]["trials"][3]["abstained"],10)
