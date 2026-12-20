from unittest import TestCase
from feature_contrast import differences,contrast


class ContrastTest(TestCase):
    def test_interaction_shared_equally(self):
        self.assertEqual(differences([0,3,1,8]),[5,3])
        with self.assertRaises(ValueError):
            differences([0,1,2])

    def test_single_changed_color_block(self):
        import numpy as np
        pair=np.zeros((2,630))
        pair[0,0]=pair[1,1]=1
        gallery=[dict(split="train",label=n) for n in ("Nova","Rowan")]
        result=contrast(gallery,pair,pair,lambda:None)
        first,second=result["scores"]
        expected=second["Rowan"]-second["Nova"]-first["Rowan"]+first["Nova"]
        self.assertGreater(expected,0)
        self.assertAlmostEqual(result["contributions"]["upper color"],expected)
        self.assertEqual(sum(x!=0 for x in result["contributions"].values()),1)
        gallery[0]["split"]="holdout"
        with self.assertRaises(ValueError):
            contrast(gallery,pair,pair,lambda:None)
