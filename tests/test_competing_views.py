import unittest

from competing_views import Candidate, evidence, single_tile


class CompetingViews(unittest.TestCase):
    def setUp(self):
        self.main = Candidate((0,0,100,60),.89,0)
        self.a = Candidate((0,0,50,60),.7,1)
        self.b = Candidate((50,0,100,60),.8,1)
        self.refs = [("Nova", self.a.box), ("Cosmo", self.b.box)]

    def test_never_pool_separate_views_or_use_primary_view(self):
        groups = {"split":[[self.a,self.b],[self.a],[self.b]], "together":[[],[self.a,self.b]]}
        result = evidence([self.main],groups,self.refs)
        self.assertEqual(result["split_warnings"],0)
        self.assertEqual(result["together_additional_paired"],1)
        duplicate = evidence([self.main],groups,[("Nova",self.a.box),("Nova",self.b.box)])
        self.assertEqual(duplicate["together_additional"],1)
        self.assertEqual(duplicate["paired"],0)

    def test_already_held_is_not_a_gain(self):
        groups = {"strong":[[],[self.a,self.b]]}
        result = evidence([self.main,self.a],groups,self.refs)
        self.assertEqual(result["strong_paired"],1)
        self.assertEqual(result["strong_additional"],0)
        self.assertEqual(result["paired_clear"],0)

    def test_charge_one_tile_per_frame_only_when_eligible(self):
        groups = {"strong":[[],[self.a,self.b],[self.a,self.b],[],[]]}
        report = dict(views=[dict(region=(0,0,w,60)) for w in [100,60,59,30,10]],
                      forward_ms=[1000,102,103,104,105])
        self.assertEqual(list(single_tile([self.main],groups,report,self.refs)),[(1,1,1,102)])
        self.assertFalse(list(single_tile([self.main,self.a],groups,report,self.refs)))
        self.assertFalse(list(single_tile([],groups,report,self.refs)))
