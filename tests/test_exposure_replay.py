from unittest import TestCase
import numpy as np

from coat_ridge import folds
from exposure_replay import evaluate


class ExposureTest(TestCase):
    def test_held_date_and_fold_identity(self):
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
