from unittest import TestCase
from importlib.util import find_spec
from unittest import skipUnless

from coat_ridge import folds
from exposure_replay import evaluate


class ExposureTest(TestCase):
    @skipUnless(find_spec("numpy"),"numpy required")
    def test_held_date_and_fold_identity(self):
        import numpy as np
        gallery=[dict(id=str(i),session=str(i),day=i//4,related_group=i,split="train",
                      label="Nova" if i%2 else "Dexter") for i in range(12)]
        vectors=np.eye(12)*.1
        vectors[:,:2]+=np.eye(2)[np.arange(12)%2]
        vectors/=np.linalg.norm(vectors,axis=1)[:,None]
        marks=[set() for _ in gallery]
        baseline=folds(gallery,vectors,marks,lambda:None)
        def run():
            return evaluate(gallery,vectors,marks,baseline,[3,0],
                            [[vectors[0],vectors[3],vectors[3]],[vectors[0]]*3],lambda:None)
        rows=run()
        self.assertEqual(rows[0]["ridge"],["Dexter","Nova","Nova"])
        self.assertEqual(rows[1]["daily"],["Dexter"]*3)
        baseline["models"][0]="changed"
        with self.assertRaises(ValueError):
            run()
        gallery[4]["split"]="holdout"
        with self.assertRaises(ValueError):
            run()

    def test_matching_parts_only(self):
        from exposure_review import merge
        from recognition import digest
        samples=[dict(id=str(i),split="train",label="Nova") for i in range(6)]
        fit=dict(results=dict(none=dict(predictions=[dict(ridge=None,daily=None)]*6)))
        parts=[dict(source=digest(fit),revision="a",gains=[.85,1.,1.15],batch=i,
                    rows=[dict(id=s["id"],ridge=[None]*3,daily=[None]*3) for s in samples[i::3]]) for i in range(3)]
        def restore(selected):
            return merge(samples,fit,selected,{"3":"FRD"})
        self.assertEqual(restore(parts)[3]["tag"],"FRD")
        for invalid in (parts[:2],parts[::-1],parts[:2]+[parts[2]|dict(revision="b")]):
            with self.assertRaises(ValueError):
                restore(invalid)
        samples[2]["split"]="holdout"
        with self.assertRaises(ValueError):
            restore(parts)

    def test_switches_distinct_from_loss(self):
        from exposure_review import summary
        rows=[dict(label="Rowan",ridge=names) for names in (
            ["Rowan","Rowan","Rowan"],[None,"Rowan","Rowan"],["Nova","Dexter","Dexter"],
            ["Dexter","Dexter","Dexter"],[None,None,"Rowan"])]
        result=summary(rows,"ridge")
        self.assertEqual((result["majority_correct"],result["majority_wrong"]),(2,2))
        self.assertEqual((result["switched_correct"],result["switched_wrong"]),(0,1))
        self.assertEqual([result[k] for k in ("correct","wrong","stable_correct","stable_wrong","switch")],
                         [2,2,1,1,1])
