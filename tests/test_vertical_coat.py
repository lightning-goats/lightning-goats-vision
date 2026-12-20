import unittest
from vertical_coat import blend,groups,summarize,transitions


class VerticalTests(unittest.TestCase):
    def test_lower_bright_patch_and_mirror(self):
        import numpy as np
        image=np.full((48,48,3),25.)
        dark=transitions(image)
        image[38:,:8]=200.
        pale=transitions(image)
        np.testing.assert_allclose(pale,transitions(image[:,::-1]))
        np.testing.assert_allclose(dark[0],pale[0])
        self.assertGreater(pale[1,5],0.)
        image[38:,:8,0]=140.
        self.assertFalse(np.allclose(pale,transitions(image)))

    def test_mass_constant(self):
        import numpy as np
        features=transitions(np.zeros((48,48,3)))[None]
        for region in ("middle","lower","both"):
            x=blend(np.ones((1,1)),features,region)
            self.assertAlmostEqual(np.linalg.norm(x),1.)
            self.assertAlmostEqual(np.linalg.norm(x[0,1:]),.5)

    def test_query_groups(self):
        row=dict(id=1,day=1,label="Rowan",split="train")
        case=dict(**row,manual=[1,2,3,4],before=dict(balanced=dict(iou=.49)))
        self.assertEqual(groups([row],dict(cases=[case])),["miss"])
        with self.assertRaises(ValueError):
            groups([row],dict(cases=[case,case]))
        with self.assertRaises(ValueError):
            groups([dict(row,split="validation")],dict(cases=[case]))

    def test_wrong_name_vs_abstention(self):
        pred=dict(ridge=["Dexter"],agreement=None,daily=["Rowan"])
        out=summarize([dict(label="Rowan")],["miss"],[pred])
        self.assertEqual(out["ridge"]["Dexter"]["false_calls"],1)
        self.assertEqual(out["ridge"]["miss"]["wrong"],1)
        self.assertEqual(out["agreement"]["miss"]["wrong"],0)
        self.assertEqual(out["daily"]["miss"]["correct"],1)
