import unittest
from detector_names import rules,measure
from detector_names_review import panel
from projected_validation import challenge


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id=i,canonical=i,label=n,session=0,split="train",
            meta=dict(backend="cuda",score=s,box=[100*i,0,100*i+50,50]))
            for i,(n,s) in enumerate([("Nova",.45),("Cosmo",.9)])]
        self.pred=[dict.fromkeys(("agreement","ridge","daily"),["Nova"])]*2

    def test_score_filter_cannot_release_conflict(self):
        result=rules(self.rows,self.pred,"agreement")
        self.assertEqual(result["raw"],["Nova","Nova"])
        self.assertEqual(result["0.4"],[None,None])
        self.assertEqual(result["0.8"],[None,None])

    def test_duplicate_support_and_exact_cutoff(self):
        self.rows[0]["meta"]["score"]=.5
        self.rows[1].update(canonical=0,label="Nova")
        self.pred[1]={}
        self.pred[1]["ridge"]=None
        calls=rules(self.rows,self.pred,"ridge")
        self.assertEqual(calls["0.5"],["Nova",None])
        self.assertEqual(calls["0.6"],[None,None])
        self.assertEqual(measure(self.rows,calls["0.5"])["targets"],1)

    def test_manual_crop_excluded_from_detector_panel(self):
        self.rows[0]["meta"]["proposal"]="visual inspection"
        with self.assertRaises(ValueError):
            panel(dict(rows=self.rows,predictions=self.pred))

    def test_validation_only_and_transfer(self):
        with self.assertRaises(ValueError):
            challenge(self.rows,self.pred)
        rows=[r|dict(split="validation",provenance=r["meta"]|dict(
              frame_size=[300,200],crop_box=r["meta"]["box"],session=0,captured_utc="now"))
              for r in self.rows]
        result=challenge(rows,self.pred)
        self.assertEqual(result["agreement"]["transfers"],1)
        self.assertEqual(result["agreement"]["guarded"]["wrong"],0)

    def test_validation_panels_match_calls(self):
        from projected_review import panels
        rows=[r|dict(split="validation",provenance=r["meta"]|dict(
              frame_size=[300,200],crop_box=r["meta"]["box"],session=0,captured_utc="now"))
              for r in self.rows]
        arm=dict(predictions=self.pred,trials=challenge(rows,self.pred))
        report=dict(rows=rows,results=dict.fromkeys(("baseline","middle","projected"),arm))
        result=panels(report)
        self.assertEqual([item["cases"][0]["actual"] for item in result],["Cosmo"]*3)
        arm["trials"]["agreement"]["transfers"]=0
        with self.assertRaises(ValueError):
            panels(report)
