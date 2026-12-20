import unittest

from prior_rear import choose,inside,score


class PriorReplayTest(unittest.TestCase):
    def test_no_future_references(self):
        days=["2026-12-"+str(i) for i in range(15,21)]
        pool={f"{d}-{i}":(d,600+i,None) for d in days for i in range(5)}
        result=choose(pool,days[3],602)
        self.assertEqual(len(set(result)),9)
        self.assertTrue(all(pool[k][0]<days[3] for k in result))
        with self.assertRaises(ValueError):
            choose(pool,days[2],602)

    def test_boundary_and_controls(self):
        box=[400,260,460,320]
        proposal=dict(box=box,score=.9)
        false=dict(box=[550,150,610,210],score=.6)
        result=score([box],[],[proposal,false],True)
        self.assertEqual(result,dict(targets=1,hits=0,added=1,unmatched=1,clear=1,upper_extras=1,
                                     interior_added=1,interior_unmatched=1,interior_upper_extras=1))
        self.assertEqual(score([box],[proposal],[proposal],False)["added"],0)
        self.assertEqual(score([],[],[false],True)["unmatched"],1)
        self.assertFalse(inside([900,150,956,220]))
        with self.assertRaises(ValueError):
            score([false["box"]],[],[],True)
        with self.assertRaises(ValueError):
            score([[10,10,80,80]],[],[],False)

    def test_edge_overlap_blocks_new_proposal(self):
        baseline=dict(box=[300,160,410,250],score=.75)
        new=dict(box=[400,160,510,250],score=.7)
        self.assertFalse(inside(baseline["box"]))
        result=score([new["box"]],[baseline],[new],False)
        self.assertEqual(result["hits"]+result["added"],0)

    def test_border_removal_counts_lost_targets(self):
        near=dict(box=[384,160,458,213],score=.8)
        outside=dict(box=[785,310,899,356],score=.75)
        result=score([near["box"]],[],[near,outside],False)
        self.assertEqual((result["added"],result["unmatched"]),(1,1))
        self.assertEqual((result["interior_added"],result["interior_unmatched"]),(0,0))
