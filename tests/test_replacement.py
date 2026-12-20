import unittest

from identity import IdentityGate, Observation
from replacement_replay import compare


class ReplacementTest(unittest.TestCase):
    def test_lost_track(self):
        result = compare("swap",burst=6,reciprocal=True)
        self.assertEqual(result["before"]["wrong_ms"],400)
        self.assertEqual(result["after"]["wrong_ms"],0)
        self.assertEqual(result["after"]["first_correct_ms"],dict(Nova=2200,Cosmo=2200))
        self.assertGreater(compare("long",burst=19,reciprocal=True)["after"]["wrong_ms"],0)

    def test_only_new_overlapping_track(self):
        for x,new,delay in [(0,True,6),(33,True,6),(34,True,3),(0,False,3)]:
            gate = IdentityGate(["Nova","Cosmo"],arrival_needed=6,replacement_iou=.5)
            gate.update(0,0,[Observation(1,{"Nova":.98},contested=True,box=(0,0,100,100))])
            gate.update(0,1,[])
            for n in range(1,delay+1):
                o = Observation(2,{"Cosmo":.96},box=(x,0,x+100,100),new_track=new and n==1)
                self.assertEqual(gate.update(0,n+1,[o]),{2:"Cosmo"} if n==delay else {})

    def test_expiry_and_presence(self):
        box = (0,0,100,100)
        for epoch,start,present in [(1,1,False),(0,4,False),(0,1,True)]:
            gate = IdentityGate(["Nova"],arrival_needed=6,replacement_iou=.5)
            old = Observation(1,{},contested=True,box=box)
            gate.update(0,0,[old])
            for tick in range(1,start):
                gate.update(0,tick,[])
            for tick in range(start,start+3):
                o = Observation(2,{"Nova":.97},box=box,new_track=tick==start)
                shown = gate.update(epoch,tick,[o,old] if present else [o])
            self.assertEqual(shown,{2:"Nova"})

    def test_threshold(self):
        for value in (0,-1,1.01,float("nan")):
            with self.assertRaises(ValueError):
                IdentityGate(["Nova"],replacement_iou=value)
