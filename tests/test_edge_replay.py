import unittest
from identity import EdgeGate,Observation
from edge_replay import compare,repeat


class BorderTests(unittest.TestCase):
    def test_all_edges_clear_votes_and_reacquire(self):
        gate=EdgeGate(["Nova"],(100,80))
        good=Observation(1,{"Nova":1.},box=(3,3,97,77))
        for box in ((2,5,30,30),(5,2,30,30),(5,5,98,30),(5,5,30,78),
                    None,(0,0,0,0),(5,5,float("nan"),30)):
            gate.update("a",0,[good])
            gate.update("a",1,[good])
            self.assertEqual(gate.update("a",2,[good]),{1:"Nova"})
            self.assertEqual(gate.update("a",3,[Observation(1,{"Nova":1.},box=box)]),{})
            self.assertFalse(gate.tracks)
            for t in (4,5):
                self.assertFalse(gate.update("a",t,[good]))
            self.assertEqual(gate.update("a",6,[good]),{1:"Nova"})
            gate.update("reset",0,[])

    def test_edge_claim_still_vetoes(self):
        gate=EdgeGate(["Nova"],(100,100))
        main=Observation(1,{"Nova":1.},box=(40,10,80,80))
        border=Observation(2,{"Nova":.81},box=(0,10,30,80))
        for i in range(6):
            self.assertFalse(gate.update(1,i,[main,border]))
        for i in (6,7):
            self.assertFalse(gate.update(1,i,[main]))
        self.assertEqual(gate.update(1,8,[main]),{1:"Nova"})
        with self.assertRaises(ValueError):
            EdgeGate(["Nova"],(100,100),conservative_claims=False)

    def test_known_wrong_vote_and_scope(self):
        r=dict(id=1,canonical=1,session=1,split="train",label="Cosmo",
               meta=dict(frame_size=[1280,720],box=[2,50,85,100]))
        a,b=compare([r],["Nova"],"train",lambda:None)["summary"]
        self.assertEqual((a["wrong"],b["wrong"]),(23,0))
        with self.assertRaises(ValueError):
            compare([r],["Nova"],"validation",lambda:None)
        with self.assertRaises(ValueError):
            repeat([r,dict(r,session=2)],["Nova","Nova"])

    def test_border_cannot_shorten_name_switch_delay(self):
        gate=EdgeGate(["Nova","Cosmo"],(100,100))
        a=Observation(1,{"Nova":1.},box=(3,10,60,90))
        b=Observation(1,{"Cosmo":1.},box=(3,10,60,90))
        for i in range(3):
            gate.update(1,i,[a])
        self.assertFalse(gate.update(1,3,[Observation(1,{"Cosmo":1.},box=(2,10,60,90))]))
        for i in range(4,8):
            self.assertFalse(gate.update(1,i,[b]))
        self.assertEqual(gate.update(1,8,[b]),{1:"Cosmo"})

    def test_panel_rejects_released_vote_and_mixed_scope(self):
        from edge_review import panel
        from recognition import digest
        meta=dict(frame_size=[1280,720],box=[2,50,85,100])
        r=dict(id=1,canonical=1,session=1,split="train",label="Cosmo",meta=meta)
        train=dict(rows=[r])
        val=dict(rows=[dict(r,id=2,canonical=2,split="validation")])
        report=dict(source=digest([train,val]),ticks=25,step_ms=200,video={},
                    results={k:compare(v["rows"],["Nova"],k,lambda:None)
                             for k,v in (("train",train),("validation",val))})
        result=panel(report,train,val)
        self.assertEqual(result["scores"]["train"][0]["wrong_ms"],4600)
        report["results"]["validation"]["cases"][0]["ticks"][1]=[0]
        with self.assertRaises(ValueError):
            panel(report,train,val)

    def test_scripted_motion_limits(self):
        from edge_motion import simulate,path
        case=dict(actual="Cosmo",vote="Nova",box=[2,344,205,553])
        self.assertEqual(simulate(case,"inward")[1]["wrong_ms"],3600)
        self.assertEqual(simulate(case,"jitter")[1]["hidden_ms"],5000)
        corrected=simulate(case,"corrected")
        self.assertEqual([r["correct_delay"] for r in corrected],[1000,1000])
        self.assertEqual([r["switches"] for r in corrected],[1,0])
        self.assertEqual(path([200,500,450,719],3),(200,497,450,716))
        with self.assertRaises(ValueError):
            path([5,5,30,30],3)
