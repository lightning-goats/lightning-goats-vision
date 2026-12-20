from importlib.util import find_spec
from unittest import TestCase,skipUnless

from coat_ridge import predict
from receipt_influence import audit,deletions


@skipUnless(find_spec("numpy"),"numpy required")
class InfluenceTest(TestCase):
    def test_block_deletion_matches_direct_refit(self):
        import numpy as np
        rng=np.random.default_rng(7)
        x=rng.normal(size=(10,6))
        gram=x@x.T+.1*np.eye(10)
        cross=rng.normal(size=(4,10))
        targets=rng.normal(size=(10,3))
        groups=[[1],[2,4,5],[0,3,6,7,8,9]]
        for group,actual in zip(groups,deletions(gram,cross,targets,groups),strict=True):
            keep=[i for i in range(10) if i not in group]
            expected=cross[:,keep]@np.linalg.solve(gram[np.ix_(keep,keep)],targets[keep])
            np.testing.assert_allclose(actual,expected,atol=1e-10)

    def test_critical_receipt(self):
        import numpy as np
        gallery=[dict(id=str(i),label="Nova" if i<2 else "Rowan",session=i//2,day=i//2,split="train")
                 for i in range(4)]
        train=np.eye(2)[[0,0,1,1]]
        _,pred=predict(gallery,train,train,[set()]*4)
        claims=[p["ridge"] for p in pred]
        result=audit(gallery,train,train,claims,lambda:None)
        self.assertEqual(result[0]["worst"],["0","1"])
        self.assertEqual(result[0]["failed"],1)
        self.assertEqual(result[0]["tested"],2)
        gallery[0]["split"]="validation"
        with self.assertRaises(ValueError):
            audit(gallery,train,train,claims,lambda:None)


class PanelTest(TestCase):
    def test_training_scope_and_complete_receipts(self):
        from influence_review import panels
        gallery=[dict(id=str(i),label="Nova" if i else "Rowan",session=i>0,day=i>0,
                      split="train",related_group=i) for i in range(3)]
        case=dict(id="0",actual="Rowan",name="Nova",reference="1",worst=["1","2"],tested=1)
        def build(row):
            return list(panels(gallery,gallery,dict(validation=False,cases=[row])))
        self.assertEqual(len(build(case)[0]["worst"]),2)
        for bad in (dict(worst=["1"]),dict(reference="0"),dict(tested=2)):
            with self.assertRaises(ValueError):
                build(case|bad)
        gallery[1]["split"]="holdout"
        with self.assertRaises(ValueError):
            build(case)
