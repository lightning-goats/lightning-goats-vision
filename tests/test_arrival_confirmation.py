import unittest

from arrival_confirmation import compare
from identity import IdentityGate, Observation


class ArrivalConfirmation(unittest.TestCase):
    def setUp(self):
        self.gate = IdentityGate(["Nova","Cosmo"],arrival_needed=6)
        self.nova = Observation(1,{"Nova":.97})
        self.cosmo = Observation(2,{"Cosmo":.97})
        self.contest = Observation(1,{"Nova":.97},contested=True)

    def test_neighbor_and_reset(self):
        for tick in range(3):
            shown = self.gate.update(0,tick,[self.nova,self.cosmo])
        self.assertEqual(shown,{1:"Nova",2:"Cosmo"})
        self.assertEqual(self.gate.update(0,3,[self.contest,self.cosmo]),{2:"Cosmo"})
        for tick in range(4,9):
            self.assertEqual(self.gate.update(0,tick,[self.nova,self.cosmo]),{2:"Cosmo"})
        self.assertEqual(self.gate.update(0,9,[self.nova,self.cosmo]),shown)

    def test_gap_resets_evidence(self):
        for missing in ([],[Observation(1,{})]):
            self.gate = IdentityGate(["Nova"],arrival_needed=6)
            self.gate.update(0,0,[self.contest])
            for tick in range(1,4):
                self.gate.update(0,tick,[self.nova])
            self.gate.update(0,4,missing)
            self.assertEqual(self.gate.update(0,4,[self.nova]),{})
            for tick in range(5,10):
                self.assertEqual(self.gate.update(0,tick,[self.nova]),{})
            self.assertEqual(self.gate.update(0,10,[self.nova]),{1:"Nova"})

    def test_expiry_and_discontinuity(self):
        for epoch,start in [(0,4),(0,2),(1,1)]:
            gate = IdentityGate(["Nova"],arrival_needed=6)
            gate.update(0,0,[self.contest])
            if start==4:
                for tick in range(1,4):
                    gate.update(0,tick,[])
            for tick in range(start,start+3):
                shown = gate.update(epoch,tick,[self.nova])
            self.assertEqual(shown,{1:"Nova"})

    def test_invalid(self):
        for n in (2,True,3.5):
            with self.assertRaises(ValueError):
                IdentityGate(["Nova"],arrival_needed=n)

    def test_recovery(self):
        # A missed frame replaces one track ID, losing its extra confirmation.
        for burst,missing,wrong,delay in [(0,False,0,1200),(5,False,0,2000),
                                         (6,True,400,2200),(7,False,200,2400),
                                         (19,False,2600,None)]:
            case = compare("swap",6,burst=burst,missing=missing,reciprocal=True)
            self.assertEqual(case["after"]["longest_wrong_ms"],wrong)
            self.assertEqual(case["after"]["first_correct_ms"],dict(Nova=delay,Cosmo=delay))
            if burst==5:
                self.assertEqual(case["before"]["longest_wrong_ms"],400)
                self.assertEqual(case["before"]["wrong_ms"],800)
