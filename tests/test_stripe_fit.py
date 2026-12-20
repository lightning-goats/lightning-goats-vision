import unittest
from stripe_fit import illumination,fold,replay
from coat_ridge import predict


class StripeTests(unittest.TestCase):
    def test_equal_mean_independent_phase(self):
        import numpy as np
        a,b=[illumination(k) for k in ("08abc","12345")]
        self.assertEqual(a.shape,(48,48,1))
        self.assertAlmostEqual(a.mean(),.775)
        self.assertAlmostEqual(b.mean(),a.mean())
        self.assertGreater(a.std(),.1)
        self.assertFalse(np.array_equal(a,b))
        np.testing.assert_array_equal(a,illumination("08abc"))

    def test_no_perturbation_reproduces_ridge_and_geometry(self):
        import numpy as np
        rows=[dict(id=str(i),split="train",label="Rowan" if i<3 else "Nova",
                   day=i%3,session=i,related_group=i) for i in range(6)]
        x=np.array([[0.,0],[0,.1],[.1,.1],[1.,1.],[.9,1.],[1.,.9]])
        marks=[set(),{"covered"},{"shape"},set(),set(),set()]
        _,a=fold(rows,x,x,x,marks)
        _,b=predict(rows,x,x,marks)
        self.assertEqual([(p["ridge"] or [None])[0] for p in a],
                         [(p["ridge"] or [None])[0] for p in b])
        self.assertEqual(a[0]["ridge"][0],"Rowan")
        self.assertIsNone(a[1]["ridge"])
        self.assertIsNone(a[2]["ridge"])
        changed=x.copy()
        changed[0]+=5
        first=replay(rows,x,x,marks,lambda:None)
        second=replay(rows,x,changed,marks,lambda:None)
        self.assertEqual(first["models"][0],second["models"][0])
        self.assertNotEqual(first["models"][1],second["models"][1])
        rows[0]["split"]="holdout"
        with self.assertRaises(ValueError):
            replay(rows,x,x,marks,lambda:None)
