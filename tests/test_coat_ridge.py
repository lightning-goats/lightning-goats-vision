from importlib.util import find_spec
from unittest import TestCase,skipUnless
from unittest.mock import Mock

from coat_ridge import evaluate,folds,predict
from recognition import NAMES


@skipUnless(find_spec("numpy"),"NumPy required")
class RidgeTests(TestCase):
    def setUp(self):
        import numpy as np
        self.samples = [dict(split="train",day=str(day),label=name,id=str(5*day+i),
                             session=str(day),related_group=str(5*day+i))
                        for day in range(4) for i,name in enumerate(NAMES)]
        self.x = np.tile(np.eye(5),(4,1))
        self.marks = [set() for _ in self.samples]

    def test_separable_and_unknown_refit(self):
        base, reports = evaluate(self.samples,self.x,self.marks,lambda:None)
        self.assertEqual(len(base["models"]),4)
        for method,metrics in reports.items():
            self.assertEqual(metrics["failure_count"],0,method)
            for row in metrics["omitted_identity"].values():
                self.assertEqual(row["rejected"],4)
                self.assertEqual(row["known_correct"],16)

    def test_fold_excludes_day_and_related_recordings(self):
        self.samples[6]["related_group"] = self.samples[1]["related_group"]
        baseline = folds(self.samples,self.x,self.marks,lambda:None)
        self.samples[1]["label"] = NAMES[0]
        self.x[6] *= .9
        changed = folds(self.samples,self.x,self.marks,lambda:None)
        self.assertEqual(changed["models"]["0"],baseline["models"]["0"])
        self.assertEqual(changed["predictions"][0],baseline["predictions"][0])
        self.assertNotEqual(changed["models"]["2"],baseline["models"]["2"])

    def test_geometry_and_nonfinite(self):
        _,rows = predict(self.samples,self.x,self.x[:2],[{"covered"},{"shape"}])
        self.assertTrue(all(all(v is None for v in r.values()) for r in rows))
        self.x[0,0]=float("nan")
        with self.assertRaises(ValueError):
            predict(self.samples,self.x,self.x[:1],[set()])

    def test_holdout_and_pause(self):
        with self.assertRaisesRegex(RuntimeError,"paused"):
            folds(self.samples,self.x,self.marks,Mock(side_effect=RuntimeError("paused")))
        self.samples[0]["split"]="holdout"
        with self.assertRaises(ValueError):
            folds(self.samples,self.x,self.marks,lambda:None)

    def test_validation_excludes_reserved_and_related_queries(self):
        from coat_ridge import validate
        gallery = self.samples[:-5]
        queries = [dict(s,split="validation") for s in self.samples[-5:]]
        def run():
            return validate(gallery,self.x[:-5],queries,self.x[-5:],self.marks[-5:],lambda:None)
        base,reports = run()
        self.assertEqual(reports["ridge"]["split"],"validation")
        self.assertEqual(reports["ridge"]["failure_count"],0)
        queries[0]["label"]=NAMES[1]
        self.assertEqual(run()[0],base)
        for key in ("day","session","id","related_group"):
            old = queries[0][key]
            queries[0][key] = gallery[0][key]
            with self.assertRaisesRegex(ValueError,"Overlapping"):
                run()
            queries[0][key] = old
        queries[0]["split"]="holdout"
        with self.assertRaises(ValueError):
            run()

    def test_daily_requires_competition_and_global_win(self):
        from coat_ridge import day_support
        name = NAMES[0]
        gallery = [dict(label=label,day=day) for day in ("a","b") for label in (name,NAMES[1])]
        self.assertTrue(day_support(gallery,[.9,.7,.75,.6],name))
        self.assertFalse(day_support(gallery,[.9,.7,.6,.6],name))
        self.assertFalse(day_support(gallery[:-1],[.9,.7,.75],name))
        self.assertFalse(day_support(gallery+[dict(label="Unknown",day="c")],[.9,.7,.75,.6,.95],name))
        self.assertFalse(day_support(gallery+[dict(label="Not a goat",day="a")],[.9,.9,.75,.6,.9],name))
        self.assertFalse(day_support([r|dict(day="a") for r in gallery],[.9,.7,.75,.6],name))

    def test_ranking_counts_outside_the_query_day(self):
        from coat_ridge import rank_audit
        import numpy as np
        result = rank_audit(self.samples,self.x,lambda:None)
        self.assertEqual(result[NAMES[0]]["stage"],{"pass":4})
        x = self.x.copy()
        x[0] = x[1]
        result = rank_audit(self.samples,x,lambda:None)
        self.assertEqual(result[NAMES[0]]["stage"]["outranked"],1)
        self.assertEqual(result[NAMES[0]]["closer"],{NAMES[1]:1})
        self.assertEqual(result[NAMES[0]]["stage"]["receipts"],3)
        x[0] = np.zeros(5)
        self.assertEqual(rank_audit(self.samples,x,lambda:None)[NAMES[0]]["stage"]["tie"],1)
        self.samples[0]["split"]="holdout"
        with self.assertRaises(ValueError):
            rank_audit(self.samples,x,lambda:None)

    def test_day_support_blocks_ridge_when_only_one_competing_day(self):
        _,rows = predict(self.samples[:5],self.x[:5],self.x[:1],[set()])
        self.assertIsNotNone(rows[0]["ridge"])
        self.assertIsNone(rows[0]["daily"])

    def test_staged_matches_direct_and_rejects_stale_or_damaged_parts(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from coat_ridge import STAGES, staged
        with TemporaryDirectory() as folder:
            path = Path(folder)/"ridge-trial-base.json"
            def run(stage, version=1):
                return staged(self.samples,self.x,self.marks,Mock(),Path(folder),
                              dict(version=version),stage,Mock())
            self.assertIsNone(run("base"))
            with self.assertRaises(FileNotFoundError):
                run("summarize")
            for stage in STAGES[1:]:
                self.assertIsNone(run(stage))
            expected = evaluate(self.samples,self.x,self.marks,Mock())
            self.assertEqual(json.dumps(expected,sort_keys=True),json.dumps(run("summarize"),sort_keys=True))
            with self.assertRaises(ValueError):
                run("summarize",2)
            data = json.loads(path.read_text())
            data["result"]["predictions"][0]["daily"]=None
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                run("summarize")


class RidgeCommandTest(TestCase):
    def test_cached_stage_and_validation_reach_runner(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from coat_ridge import main
        with TemporaryDirectory() as tmp, patch("coat_ridge.ROOT",Path(tmp)), \
                patch("coat_ridge.diagnostic") as guard, patch("coat_ridge.Store") as store, \
                patch("coat_ridge.run") as run:
            (Path(tmp)/"config.json").write_text('{"database":"test"}')
            check = guard.return_value.__enter__.return_value
            main(["dataset","--guarded","--cached-gallery","--stage","base"])
            guard.assert_called_once_with(True)
            run.assert_called_once_with(store.return_value,Path("dataset"),check,
                                        validation=False,cached=True,stage="base")
            main(["dataset","--cached-gallery","--validation"])
            run.assert_called_with(store.return_value,Path("dataset"),check,
                                   validation=True,cached=True,stage=None)

@skipUnless(find_spec("numpy"),"NumPy required")
class PreparedTests(TestCase):
    def test_fit_once_then_reuse_after_input_changes(self):
        import numpy as np
        from coat_ridge import prepare
        train=np.eye(5)
        gallery=[dict(id=n,day=n,session=n,label=n,split="train") for n in NAMES]
        model,expected=predict(gallery,train,train,[set()]*5)
        checksum,classify=prepare(gallery,train)
        self.assertEqual(checksum,model)
        train[:]=0
        gallery[0]["label"]=NAMES[1]
        for i,q in enumerate(np.eye(5)):
            self.assertEqual(classify(q[None,:],[set()]),[expected[i]])
        with self.assertRaises(ValueError):
            classify(np.eye(5),[])
