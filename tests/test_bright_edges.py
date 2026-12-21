from importlib.util import find_spec
from unittest import TestCase,skipUnless
from bright_edges import tally,transform


class BrightTest(TestCase):
    @skipUnless(find_spec("numpy"),"optional NumPy")
    def test_stop_at_first_dark_pixel_and_cap(self):
        import numpy as np
        from coat_probe import coat_features
        image=np.zeros((48,48,3))
        image[:,2:10]=255
        original=coat_features(image)["combined"]
        self.assertEqual(transform(image,original)[1],0)
        image[:,0]=144
        image[:,30:]=255
        original=coat_features(image)["combined"]
        before=original.copy()
        changed,count=transform(image,original)
        self.assertEqual(count,13*48)
        np.testing.assert_array_equal(before,original)
        np.testing.assert_array_equal(changed[144:],original[144:])
        self.assertFalse(np.array_equal(changed[:144],original[:144]))
        self.assertAlmostEqual(np.linalg.norm(changed),1)

    def test_costs_include_wrong_to_wrong(self):
        results=tally([dict(actual="Nova",ridge=pair) for pair in
                      [("Cosmo","Rowan"),("Nova","Rowan"),("Cosmo",None),(None,"Nova")]],"ridge")
        self.assertEqual(results["changed"],4)
        for k in ("avoided","introduced","gained","lost"):
            self.assertEqual(results[k],1)

    def test_panel_excludes_nontraining_and_altered_totals(self):
        from bright_panel import METHODS,RULE,panel
        row=dict(id="a",actual="Nova",day="one",**{m:["Nova",None] for m in METHODS})
        data=dict(rule=RULE,rows=[row],scores={m:tally([row],m) for m in METHODS})
        sample=dict(id="a",label="Nova",day="one",split="train")
        self.assertEqual(panel(data,[sample])[0]["ridge"]["assisted"],"Abstain")
        with self.assertRaises(ValueError):
            panel(data,[sample|dict(split="holdout")])
        data["scores"]["ridge"]["changed"]=0
        with self.assertRaises(ValueError):
            panel(data,[sample])
