import unittest
import numpy as np
from lighting_projection import basis,project,trial
from recognition import NAMES


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        self.lighting={}
        vectors=[]
        for day in range(3):
            for n,name in enumerate(NAMES):
                for k,tag in enumerate("ODSM"):
                    key=len(vectors)
                    self.rows.append(dict(id=key,label=name,split="train",day=day,
                                          session=key,related_group=key))
                    self.lighting[key]=tag
                    v=np.eye(8)[n]
                    if k:
                        v[4+k]=.2
                    vectors.append(v)
        self.v=np.stack(vectors)

    def test_recovers_identity_and_preserves_norm(self):
        q,counts=basis(self.rows,self.v,self.lighting)
        self.assertEqual(counts,dict(D=15,S=15,M=15))
        x=project(self.v,q)
        np.testing.assert_allclose(x[:4],np.tile(np.eye(8)[0],(4,1)),atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.)
        with self.assertRaises(ValueError):
            project(np.zeros((1,8)),q)

    def test_no_test_or_missing_identity_tags_needed(self):
        def run(tags):
            return trial(self.rows,self.v,[set()]*len(self.rows),tags,lambda:None)
        orig,p=run(self.lighting)
        altered={i:("O" if i<20 else v) for i,v in self.lighting.items()}
        models,preds=run(altered)
        self.assertEqual(orig[0],models[0])
        self.assertEqual(p[:20],preds[:20])
        reduced={r["id"]:self.lighting[r["id"]] for r in self.rows if r["label"]!="Rowan"}
        _,unknown=trial(self.rows,self.v,[set()]*len(self.rows),reduced,lambda:None,"Rowan")
        self.assertEqual(sum(v is not None for v in unknown),12)

    def test_reject_incomplete_training_data(self):
        with self.assertRaises(ValueError):
            basis(self.rows,self.v,dict.fromkeys(self.lighting,"O"))
        self.rows[-1]["split"]="validation"
        with self.assertRaises(ValueError):
            basis(self.rows,self.v,self.lighting)

    def test_shared_and_changed_mistakes(self):
        from projection_review import totals
        a,b=dict(name="Nova"),dict(name="Cosmo")
        cases=[dict(label="Rowan",unknown=v) for v in ([a,a],[a,b],[None,b],[a,None])]
        stats=totals(cases,"unknown")
        self.assertEqual(stats["both_wrong"],1)
        self.assertEqual(stats["new_wrong"],2)
        self.assertEqual(stats["original_wrong"],3)
        self.assertEqual(stats["projected_wrong"],3)

    def test_dashboard_rejects_query_reference_and_omitted_name(self):
        from projection_review import join
        empty=dict(agreement=None)
        rows=[dict(id=i,label="Rowan",split="train",day=i,session=i,related_group=i) for i in range(2)]
        notes=dict(lighting={0:"S",1:"D"})
        base=dict(results=dict(middle=dict(predictions=[empty,empty])))
        missing=dict(result=dict(Rowan=dict(queries=[dict(id=i,prediction=empty) for i in range(2)])))
        pair=dict(predictions=[empty,empty])
        args=rows,notes,base,missing
        self.assertEqual(len(join(*args,pair,pair)),2)
        with self.assertRaises(ValueError):
            join(*args,dict(predictions=[dict(agreement=["Rowan",0,.4]),empty]),pair)
        with self.assertRaises(ValueError):
            join(*args,pair,dict(predictions=[dict(agreement=["Rowan",1,.4]),empty]))
