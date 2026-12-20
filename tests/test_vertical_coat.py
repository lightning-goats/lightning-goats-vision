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

    def test_review_rejects_mismatched_summary_and_source(self):
        from vertical_review import join
        from vertical_coat import CONFIG
        from recognition import digest
        rows=[dict(id=1,label="Dexter",split="train",day=2)]
        herd=dict(cases=[])
        trial=dict(predictions=[dict(ridge=["Dexter"],agreement=None,daily=None)])
        base=dict(selection=digest(rows),results=dict(none=trial))
        summary=summarize(rows,["unmarked"],trial["predictions"])
        keys=("original","middle","lower","both")
        report=dict(config=CONFIG,source=digest([base,herd]),results=dict.fromkeys(keys,trial),
                    summary=dict.fromkeys(keys,summary))
        self.assertEqual(join(rows,base,herd,report)[0]["calls"]["middle"]["ridge"],"Dexter")
        with self.assertRaises(ValueError):
            join(rows,base,herd,dict(report,source="stale"))
        report["summary"]["middle"]={}
        with self.assertRaises(ValueError):
            join(rows,base,herd,report)

    def test_unseen_goat_is_absent_from_every_fit(self):
        import numpy as np
        from vertical_unknown import unknown,NAMES
        from unittest.mock import patch
        rows=[dict(id=i,day=i//5,label=NAMES[i%5],session=i,related_group=i,split="train") for i in range(15)]
        rows[0]["related_group"]=6
        def spy(train,x,q,marks):
            for i in q[:,0]:
                for key in ("label","day","session","related_group"):
                    self.assertNotIn(rows[i][key],{r[key] for r in train})
            return "model",[dict(agreement=None,ridge=None,daily=None)]*len(q)
        with patch("vertical_unknown.predict",spy):
            report=unknown(rows,np.arange(15)[:,None],[set()]*15,lambda:None)
        for name in NAMES:
            self.assertEqual(report[name]["votes"]["agreement"],{"withheld":3})
