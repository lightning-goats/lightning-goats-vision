import unittest
from facial_pattern import features


class PatternTests(unittest.TestCase):
    def test_flip_and_placement(self):
        import numpy as np
        image=np.zeros((48,48,3),np.uint8)
        image[12:18,16:20]=200
        a=features(image)
        b=features(image[:,::-1])
        c=features(np.roll(image,12,axis=0))
        for k in a:
            np.testing.assert_allclose(a[k],b[k])
        np.testing.assert_allclose(a["pooled"],c["pooled"])
        self.assertFalse(np.array_equal(a["spatial"],c["spatial"]))

    def test_no_wrap_or_unsigned_subtraction(self):
        import numpy as np
        x=np.full((48,48,3),240,np.uint8)
        x[:,:24]=0
        self.assertFalse(features(x)["spatial"].any())
        x[:,8:10]=255
        self.assertTrue(features(x)["pooled"].any())
        with self.assertRaises(ValueError):
            features(x[:24])

    def test_veto_only_on_original_validation_nova(self):
        from pattern_validation import evaluate
        rows=[dict(split="validation",label=n,session=i,id=i,canonical=i)
              for i,n in enumerate(("Nova","Cosmo","Dexter","Newton"))]
        calls=["Nova","Nova","Dexter",None]
        result=evaluate(rows,calls,{0:.2,1:-.2})
        self.assertEqual((result["correct"],result["wrong"]),(2,0))
        with self.assertRaises(ValueError):
            evaluate(rows,calls,{0:.2})
        rows[2]["split"]="holdout"
        with self.assertRaises(ValueError):
            evaluate(rows,calls,{0:.2,1:-.2})

    def test_validation_panel_keeps_incorrect_claims_visible(self):
        from pattern_review import validation_cases
        from facial_pattern import CONFIG
        from recognition import digest
        base=dict(validation=True,cases=[dict(id=k,name="Nova",actual=k) for k in ["Nova","Rowan"]])
        loc=dict(source="same",predictions=[dict(id=k,box=[1,2,3,4]) for k in ["Nova","Rowan"]])
        report=dict(source="same",locator=digest(loc),config=CONFIG,
                    trials=dict(spatial=dict(scores={"Nova":.1,"Rowan":-.1})))
        items=validation_cases(base,loc,report)
        self.assertEqual(items[0]["name"],"Rowan")
        self.assertEqual(len(items),2)
        del report["trials"]["spatial"]["scores"]["Rowan"]
        with self.assertRaises(ValueError):
            validation_cases(base,loc,report)

    def test_posthoc_geometry_is_bound_to_scores(self):
        from pattern_review import add_audit
        from recognition import digest
        cases=[dict(id="q",auto=[0,0,8,8],scores=dict(spatial=-.2))]
        audit=dict(source=digest(cases),role="post-hoc validation only",reviewer="assistant",
                   items=[dict(id="q",auto=[0,0,8,8],manual=[0,0,4,8],iou=.5)])
        result=add_audit(cases,audit)
        self.assertEqual(result[0]["scores"],cases[0]["scores"])
        self.assertNotIn("manual",cases[0])
        audit["items"][0]["iou"]=1
        with self.assertRaises(ValueError):
            add_audit(cases,audit)
