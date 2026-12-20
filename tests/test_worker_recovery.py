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
