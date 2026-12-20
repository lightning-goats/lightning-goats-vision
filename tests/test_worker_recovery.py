from types import SimpleNamespace
from unittest import TestCase
from PIL import Image

from worker_recovery import alter,evaluate,CUT,RESUME


class WorkerRecoveryTests(TestCase):
    def test_local_freeze_keeps_current_surroundings(self):
        frozen=Image.new("RGB",(160,90),"blue")
        latest=Image.new("RGB",frozen.size,"red")
        prior=[SimpleNamespace(box=(20,20,60,60))]
        result,boxes=alter("region",CUT,latest,[],frozen,prior)
        self.assertEqual(boxes,prior)
        self.assertEqual(result.getpixel((30,30)),(0,0,255))
        self.assertEqual(result.getpixel((120,60)),(255,0,0))
        self.assertEqual(latest.getpixel((30,30)),(255,0,0))
        self.assertEqual(alter("region",RESUME,latest,[],frozen,prior),(latest,[]))

    def test_recovery_uses_same_name_after_fresh_evidence(self):
        rows=[dict(ms=i*200,names=["Cosmo"],reason=None) for i in range(18)]
        for r in rows[CUT:RESUME]:
            r.update(names=[],reason="repeat")
        rows[RESUME]["names"]=["Nova"]
        rows[RESUME+1]["names"]=[]
        self.assertEqual(evaluate(rows)["return_ms"],400)
        self.assertEqual(evaluate(rows)["stale"],0)
        rows[CUT]["names"]=["Newton"]
        self.assertEqual(evaluate(rows)["stale"],1)
        rows[CUT-1]["names"]=[]
        with self.assertRaises(ValueError):
            evaluate(rows)

    def test_moving_patch_outside_frozen_box(self):
        image=Image.new("RGB",(960,540),"gray")
        prior=[SimpleNamespace(box=(60,230,240,420))]
        p,_=alter("motion",CUT,image,[],image,prior)
        q,_=alter("motion",CUT+1,image,[],image,prior)
        self.assertEqual(p.getpixel((100,290)),q.getpixel((100,290)))
        self.assertNotEqual(p.getpixel((780,290)),q.getpixel((780,290)))

    def test_repeated_descriptor_cannot_vote_or_remove_duplicate_veto(self):
        from identity import Observation
        from private_identity import FreshGate
        from tracking import Match
        gate=FreshGate(["Nova","Cosmo"],(960,540))
        def update(i,frozen,rival):
            tracks=[Match(1,False),Match(2,False)]
            gate.observe(tracks,[frozen,i])
            return gate.update("test",i,[Observation(1,{"Nova":1},box=(40,20,140,80)),
                                         Observation(2,{rival:1},box=(350,250,420,310))])
        for i in range(3):
            result=update(i,i,"Cosmo")
        self.assertEqual(result,{1:"Nova",2:"Cosmo"})
        self.assertEqual(update(3,2,"Cosmo"),{2:"Cosmo"})
        for i in range(4,9):
            self.assertEqual(update(i,2,"Nova"),{})
        for i in range(9,12):
            result=update(i,i,"Cosmo")
        self.assertEqual(result,{1:"Nova",2:"Cosmo"})
        self.assertTrue(all(len(history)==3 for history in gate.recent.values()))
        gate.observe([],[])
        self.assertEqual(gate.recent,{})

    def test_never_cleared_is_not_instant_recovery(self):
        rows=[dict(ms=i*200,names=["Cosmo"],reason=None) for i in range(18)]
        result=evaluate(rows)
        self.assertEqual(result["stale"],3)
        self.assertIsNone(result["return_ms"])

    def test_comparison_never_exposes_names_or_pairs_changed_clocks(self):
        from recovery_review import comparison
        rows=[dict(ms=100+200*i,names=["Cosmo"],reason=None) for i in range(18)]
        a=dict(model="a",source="b",rule="ridge",strict=False,frames=dict(clock=rows))
        data=comparison([a])
        self.assertNotIn("Cosmo",str(data))
        self.assertEqual(data["groups"][0]["stale"],3)
        self.assertIsNone(data["groups"][0]["returned"])
        with self.assertRaises(ValueError):
            comparison([a,a|dict(rule="agreement")])
        with self.assertRaises(ValueError):
            comparison([a,a|dict(frames=dict(region=rows[:-1]))])

    def test_local_luminance_requires_multiple_changed_sites(self):
        from private_identity import same_picture
        base=bytes(576)
        self.assertTrue(same_picture(base,bytes([14])*576))
        self.assertTrue(same_picture(base,bytes([255])*3+bytes(573)))
        self.assertFalse(same_picture(base,bytes([15])*4+bytes(572)))

    def test_same_position_excludes_motion_of_box_alone(self):
        from private_identity import FreshGate,luminance
        from tracking import Match
        im=Image.new("RGB",(160,90),"gray")
        im.paste("white",(35,20,75,60))
        gate=FreshGate(["Newton"],im.size)
        for x in (15,18,21):
            b=(x,20,x+80,70)
            gate.observe([Match(1,False)],[luminance(im,b)],image=im,boxes=[b])
            self.assertEqual(gate.repeated,set() if x==15 else {1})
        im.paste("black",(45,30,60,50))
        gate.observe([Match(1,False)],[luminance(im,b)],image=im,boxes=[b])
        self.assertFalse(gate.repeated)
