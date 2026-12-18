import unittest

from edge_compare import WIDE_PEN, assigned, compare


class EdgeComparisonTest(unittest.TestCase):
    def test_lower_scores_cannot_displace_a_strong_match(self):
        box = [80,100,180,200]
        high = dict(box=box,score=.4)
        weak = dict(box=box,score=.2)
        first, added, errors = assigned([box], [high, weak, dict(box=[500,50,560,120],score=.3)])
        self.assertEqual((first,added),({0},set()))
        self.assertEqual((errors["weak_duplicates"],errors["weak_unmatched"]),(1,1))

    def test_count_swaps_at_equal_totals_and_check_source(self):
        edge,center = [100,10,200,140],[128,150,896,300]
        records = [dict(source="a",targets=[edge,center])]
        def report(region,box):
            return dict(detector="model",trace=dict(convolutions={"CUDAExecutionProvider":1}),
                        frames=[dict(source="a",region=region,forward_ms=[42],
                                     predictions=[dict(box=box,score=.8)],
                                     strong=dict(hits=1),additional_hits=0)])
        full = report([0,0,1280,720],center)
        wide = report(WIDE_PEN,edge)
        result = compare(records,full,wide)
        self.assertEqual(result["0.40"]["edge"]["wide_only"],1)
        self.assertEqual(result["0.20"]["interior"]["full_only"],1)
        wide["frames"][0]["source"]="b"
        with self.assertRaises(ValueError):
            compare(records,full,wide)
