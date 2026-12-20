from unittest import TestCase

from sequence_interruption import plan, score


class InterruptionTest(TestCase):
    def setUp(self):
        self.frames = [dict(detections=[] if i==14 else [
            dict(vote="Nova",track=1,blocked=False)]) for i in range(18)]
        tag = dict(id="1",name="Nova",box=[.4,.4,.2,.2])
        self.rows = [(i*200,[tag] if 2<=i<=13 or i==17 else []) for i in range(19)]

    def test_fresh_votes_and_missed_frame(self):
        baseline = plan(self.rows)
        replay = plan(self.rows,self.frames)
        self.assertEqual([i for i,(_,tags) in enumerate(replay) if tags],[2,3,4,5,6,12,13,17])
        self.assertFalse(baseline[17][1])
        self.frames[11]["detections"][0]["blocked"]=True
        with self.assertRaises(ValueError):
            plan(self.rows,self.frames)

    def test_clear_and_recovery(self):
        events = []
        paints = []
        for i,(stamp,tags) in enumerate(plan(self.rows,self.frames)):
            epoch = min(3,max(0,i-6))
            seq = i+1 if not epoch else max(0,i-9)
            event = dict(epoch=str(epoch),seq=seq,stamp=1000+stamp)
            events.append(event)
            paints.append(event|dict(age=12,tags=[["Nova",[500,400]]] if tags else []))
        data = dict(start=1000,events=events)
        def check():
            return score(paints,data,self.rows,[1000,1000],self.frames)
        result=check()
        self.assertEqual((result["clear_ms"],result["blank_ms"],result["recovery_ms"]),(12,1000,412))
        paints[7]["tags"]=paints[6]["tags"]
        with self.assertRaises(ValueError):
            check()
        paints[7]["tags"]=[]
        paints[7]["epoch"]=events[7]["epoch"]="0"
        with self.assertRaises(ValueError):
            check()
