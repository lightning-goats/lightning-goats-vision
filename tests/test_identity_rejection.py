import unittest
from unittest.mock import patch

import numpy as np

from identity_rejection import confidence, fit, fold, metrics, signals


class RejectionTest(unittest.TestCase):
    def test_regularized(self):
        a,b = [0.,1.,2.,0.,1.],[1.,1.,2.,0.,1.]
        model = fit([(a,0),(b,1)]*10)
        self.assertGreater(confidence(model,b),confidence(model,a))
        self.assertIsNone(confidence(model,None))
        with self.assertRaises(ValueError):
            fit([(a,1)])

    def test_no_new_name(self):
        rows = [dict(id="a",label="Nova"),dict(id="b",label="Rowan")]
        guesses = [dict(ridge=["Nova"]),dict(ridge=None)]
        result = metrics(rows,guesses,{"a":.94,"b":None})
        self.assertEqual(result["0.9"]["counts"]["correct"],1)
        self.assertEqual(result["0.98"]["counts"]["held"],2)
        self.assertIsNone(signals(guesses[1],[],[]))

    def test_outer_exclusion(self):
        rows = [dict(day=i,session=i,related_group=g,split="train",label="Nova",id=str(i))
                for i,g in enumerate([1,1,2,3])]
        baseline = dict(models={0:"key"},predictions=[dict(ridge=None)])
        with patch("identity_rejection.train",return_value={}) as train,patch(
                "identity_rejection.predict",return_value=("key",baseline["predictions"])):
            fold(rows,np.eye(4),[set()]*4,0,lambda:None,baseline)
            self.assertEqual(train.call_args.args[0],rows[2:])
        rows[2]["split"] = "holdout"
        with self.assertRaises(ValueError):
            fold(rows,np.eye(4),[],0,lambda:None,baseline)
