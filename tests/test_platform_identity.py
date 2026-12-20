import unittest

from recognition import NAMES
from platform_identity import exclude,reviewed,score


class PlatformIdentityTest(unittest.TestCase):
    def test_group_exclusion(self):
        def row(n,name):
            return dict(session=n,related_group=n,label=name,day=n,split="train")
        refs=[row(i+1,name) for i,name in enumerate(NAMES)]
        refs.extend([row(0,"Nova"),row(0,"Nova")|dict(session=10),
                     row(9,"Nova")|dict(related_group=0)])
        manifest=dict(samples=refs)
        self.assertEqual(exclude(refs,manifest,0)[0],list(range(5)))
        refs[5]["split"]="holdout"
        with self.assertRaises(ValueError):
            exclude(refs[:5],manifest,0)

    def test_alignment(self):
        box=[0,0,100,100]
        rows=[dict(label="Nova",session=1) for i in range(3)]
        metadata=[dict(offset_s=i*.2,session=1,detector="d",box=box,frame_size=[1920,1080]) for i in range(3)]
        trace=dict(detector="d",frames=[dict(timestamp=i*.2,items=[dict(box=box)]) for i in range(3)])
        def run():
            return reviewed(rows,metadata,dict(boxes=[box]*3),trace)
        for i in range(3):
            metadata[i]["offset_s"]=trace["frames"][i]["timestamp"]=.1+.2*i
        self.assertEqual(run(),("Nova",[0,1,2]))
        rows[1]["label"]="Rowan"
        with self.assertRaises(ValueError):
            run()
        rows[1]["label"]="Nova"
        metadata[2]["offset_s"]=.3
        with self.assertRaises(ValueError):
            run()

    def test_missing_and_reacquisition(self):
        ids=[1,1,1,None,1,1,1]
        r=score(ids,[i/5 for i in range(7)],[dict(ridge=(n,)) for n in ["Nova"]*3+["Rowan"]*3],"Nova","ridge")
        self.assertEqual([x[-1] for x in r["rows"]],[None,None,"Nova",None,None,None,"Rowan"])
        self.assertEqual((r["switches"],r["wrong_ms"],r["unnamed_ms"]),(1,200,1000))
