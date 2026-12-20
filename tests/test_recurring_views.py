from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from recurring_views import similarities, select


@skipUnless(find_spec("numpy"),"NumPy required")
class RecurringTest(TestCase):
    def test_shift_gain_constant_and_aspect(self):
        import numpy as np
        base = np.random.default_rng(1).integers(0,100,(16,16))
        shifted = np.roll(base, (1,-1), (0,1))*2+20
        scores = similarities(np.stack([base,shifted,base,base*0]),[1,1,1.5,1],Mock())
        self.assertAlmostEqual(scores[0,1],1)
        np.testing.assert_array_equal(scores,scores.T)
        self.assertFalse(scores[2:].any())
        self.assertFalse(scores.diagonal().any())

    def test_no_wraparound(self):
        import numpy as np
        base = np.zeros((16,16))
        base[:,0] = 255
        scores = similarities(np.stack([base,base[:,::-1]]),[1,1],Mock())
        self.assertLess(scores.max(),.1)

    def test_purge_entire_date_and_exclude_related(self):
        import numpy as np
        rows = [dict(day=str(i//2), id=str(i), label="Nova", session=str(i),
                     related_group=str(i), split="train", captured_utc=str(i)) for i in range(8)]
        rows[2]["session"] = "0"
        rows[3]["related_group"] = "1"
        rows[6]["label"] = "Cosmo"
        edges = np.zeros((8,8),bool)
        for i,j in [(0,4),(1,6),(4,5),(4,6),(5,7)]:
            edges[i,j] = edges[j,i] = True
        self.assertEqual(select(rows,"0",edges,"baseline"),([4,5,6,7],[0,1]))
        self.assertEqual(select(rows,"0",edges,"exclude"),([5,7],[0,1]))
        self.assertEqual(select(rows,"0",edges,"thin"),([4,6,7],[0,1]))
        rows[2]["split"] = "holdout"
        with self.assertRaises(ValueError):
            select(rows,"0",edges,"thin")


class FrozenTest(TestCase):
    def test_only_reserved_additions_allowed(self):
        from recurring_views import unchanged
        base = dict(samples=[dict(id="a",split="train"),dict(id="b",split="holdout")])
        def add(split):
            return dict(samples=base["samples"]+[dict(id="c",split=split)])
        self.assertTrue(unchanged(base,add("holdout")))
        self.assertFalse(unchanged(base,add("validation")))
        self.assertFalse(unchanged(base,add("train")))
        self.assertFalse(unchanged(base,dict(samples=base["samples"][:1])))
        self.assertFalse(unchanged(base,dict(samples=[base["samples"][0],dict(id="b",split="train")])))


@skipUnless(find_spec("numpy"),"NumPy required")
class ProposalSensitivityTest(TestCase):
    def test_every_proposal_counts(self):
        import numpy as np
        from recurring_validation import partition_scores
        scores = np.eye(5)
        scores[1,4] = scores[4,1] = .85
        scores[3,4] = scores[4,3] = .9
        self.assertEqual(partition_scores(scores,3),
                         dict(keep=[0,2],pairs=[[1,1]],related=[[0,1]]))
        with self.assertRaises(ValueError):
            partition_scores(scores,5)
