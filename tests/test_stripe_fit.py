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

    def test_tagged_queries_and_changed_calls(self):
        from stripe_review import panels
        rows=[dict(id=i,split="train",label="Rowan") for i in range(3)]
        cases=[dict(id=i,actual="Rowan",tag="LUS" if i==1 else None,
                    calls=dict(original=None,uniform=None,striped="Nova" if i==2 else None)) for i in range(3)]
        tagged,all_rows,*_=panels(rows,cases)
        self.assertEqual(tagged["items"],[cases[1]])
        self.assertEqual(all_rows["items"],[cases[2]])
        self.assertEqual(all_rows["metrics"]["striped"],dict(correct=0,wrong=1))
        rows[0]["split"]="validation"
        with self.assertRaises(ValueError):
            panels(rows,cases)

    def test_kernel_average_matches_explicit_pairwise_mean(self):
        import numpy as np
        from coat_ridge import CONFIG
        rows=[dict(id=str(i),split="train",label="Rowan" if i<2 else "Nova") for i in range(4)]
        x=np.array([[.05],[.12],[.77],[1.]])
        extra=np.array([[.08],[.17],[.69],[.91]])
        q=np.array([[.12],[.92]])
        _,calls=fold(rows,x,extra,q,[set(),set()])
        scale=np.median([(a-b)**2 for i,a in enumerate(x[:,0]) for b in x[:i,0]])
        points=list(zip(x[:,0],extra[:,0]))
        def mean(a,b):
            return np.mean([np.exp(-(i-j)**2/scale) for i in a for j in b])
        gram=np.array([[mean(a,b) for b in points] for a in points])
        weights=np.linalg.solve(gram+CONFIG["ridge"]*np.eye(4),np.repeat(np.eye(2),2,axis=0))
        for query,call in zip(q,calls):
            score=np.array([mean(query,a) for a in points])@weights
            self.assertAlmostEqual(call["ridge"][1],max(score))
            self.assertAlmostEqual(call["ridge"][2],abs(score[0]-score[1]))
