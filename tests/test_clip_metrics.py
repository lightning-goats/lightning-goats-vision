import json
from pathlib import Path
import tempfile
from unittest import TestCase

from clip_metrics import current,score
from clip_review import frame
from recognition import digest

BOX=[20,20,200,200]
RIGHT=[400,400,600,600]


def synthetic_run(store,key):
    with store.connect() as db:
        m=json.loads(db.execute("SELECT manifest FROM clip_index WHERE session=?",(key,)).fetchone()[0])
        frames=[dict(ms=f["ms"],detections=[dict(box=BOX,name="Rowan" if i in (4,5) else "Dexter")])
                for i,f in enumerate(m["frames"])]
        frames[4]["detections"].append(dict(box=RIGHT,name="Rowan"))
        frames[7]["detections"]=[]
        run=dict(index=digest(m),session=key,frames=frames)
        db.execute("INSERT INTO clip_runs VALUES (?,?)",(key,json.dumps(run|dict(checksum=digest(run)))))
    return m,run


def mark(store,key,i):
    old=frame(store,key,i)[1]
    status,_=frame(store,key,i,edit=dict(revision=old["revision"],hash=old["hash"],
        boxes=[dict(box=BOX,name="Dexter")],crossing=i in (4,5)))
    if status!=200:
        raise ValueError("Fixture conflict")


class ClipScoreTest(TestCase):
    def setUp(self):
        from test_clip_review import fixture
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store,self.key=fixture(Path(tmp.name))
        self.m,self.run=synthetic_run(self.store,self.key)

    def test_completion_and_revisions(self):
        for i in range(11):
            mark(self.store,self.key,i)
        before=current(self.store,self.key)
        self.assertEqual(before["pending"],[11])
        self.assertNotIn("metrics",before)
        mark(self.store,self.key,11)
        r=current(self.store,self.key)["metrics"]
        self.assertEqual(r["scope"],"training")
        self.assertEqual(r["overall"]["correct"],9)
        self.assertEqual(r["overall"]["named"],12)
        self.assertEqual(r["overall"]["switches"],2)
        self.assertEqual(r["detections"],dict(hits=11,misses=1,extra=1))
        self.assertEqual(r["longest_error_ms"],400)
        self.assertEqual(r["crossings"][0]["wrong_frames"],2)
        self.assertEqual(len(r["duplicate_frames"]),1)
        mark(self.store,self.key,0)
        self.assertNotEqual(current(self.store,self.key)["metrics"]["review_digest"],r["review_digest"])
        f=frame(self.store,self.key,0)[1]
        frame(self.store,self.key,0,edit=dict(revision=2,hash=f["hash"],boxes=[]))
        self.assertEqual(current(self.store,self.key)["pending"],[0])

    def test_conditions_separate_stationary_and_hidden_goats(self):
        edits=[dict(frame=i,revision=1,boxes=[],crossing=False) for i in range(12)]
        for i in (0,1,4,5,7):
            edits[i]["boxes"]=[dict(name="Dexter",box=BOX,motion="still",
                                     visibility="occluded" if i==5 else "clear")]
        edits[4]["boxes"].append(dict(name="Unknown",box=RIGHT,motion="moving",visibility="clear"))
        edits[2]["boxes"]=[dict(name="Dexter",box=BOX)]
        self.run["frames"][1]["detections"][0]["name"]=None
        r=score(self.key,self.m,edits,self.run)
        c=r["conditions"]
        self.assertEqual(c["clear_still"],dict(visible=4,correct=1,wrong=1,missed=1,withheld=1,
                                                unresolved_named=0,frames=[0,1,4,7]))
        self.assertEqual(c["motion_still"]["wrong"],2)
        self.assertEqual(c["visibility_occluded"]["frames"],[5])
        self.assertEqual(c["visibility_clear"]["frames"],[0,1,4,7])
        self.assertEqual(c["clear_moving"]["unresolved_named"],1)
        self.assertEqual(c["motion_unsure"]["visible"],1)
        edits[0]["boxes"][0]["motion"]="moving"
        changed=score(self.key,self.m,edits,self.run)
        self.assertEqual(changed["overall"],r["overall"])
        self.assertNotEqual(changed["review_digest"],r["review_digest"])

    def test_unknown_empty_and_alignment(self):
        edits=[dict(frame=i,revision=1,boxes=[],crossing=False) for i in range(12)]
        edits[0]["boxes"]=[dict(name="Unknown",box=BOX)]
        def calculate():
            return score(self.key,self.m,edits,self.run)
        result=calculate()
        self.assertEqual(result["unknown_visible"],1)
        self.assertEqual(result["overall"]["unmatched_tags"],11)
        self.assertIsNone(result["overall"]["coverage"])
        self.run["frames"][1]["ms"]+=1
        with self.assertRaises(ValueError):
            calculate()
        self.run["frames"][1]["ms"]-=1
        self.run["frames"].pop()
        with self.assertRaises(ValueError):
            calculate()

class SensitivityTest(TestCase):
    def test_missed_and_withheld(self):
        from test_clip_review import fixture
        from clip_sensitivity import audit
        with tempfile.TemporaryDirectory() as tmp:
            store,key=fixture(Path(tmp))
            m,run=synthetic_run(store,key)
            notes=dict(session=key,frames=[dict(ms=f["ms"],hash=f["hash"],crossing=False,targets=[
                dict(name="Dexter",box=BOX,uncertain=False),dict(name="Unknown",box=RIGHT,uncertain=True)])
                for f in m["frames"]])
            results=audit(store,notes)["results"]
            self.assertEqual(current(store,key)["pending"],list(range(12)))
            self.assertEqual(results["conservative"]["overall"]["visible"],12)
            self.assertEqual(results["inclusive"]["overall"]["visible"],24)
            self.assertEqual(results["inclusive"]["breakdown"]["unresolved"],
                             dict(visible=12,missed=11,withheld=0,named=1))
            run["frames"][0]["detections"][0]["name"]=None
            edits=[dict(frame=i,revision=1,crossing=False,boxes=[dict(name="Dexter",box=BOX)]) for i in range(12)]
            result=score(key,m,edits,run)
            self.assertEqual(result["breakdown"]["identifiable"],dict(visible=12,missed=1,withheld=1,named=10))
            self.assertEqual([g["state"] for g in result["gaps"]],["withheld","missed"])
            notes["frames"][0]["hash"]="invalid"
            with self.assertRaisesRegex(ValueError,"Changed frame"):
                audit(store,notes)
            notes["frames"][0]["hash"]=m["frames"][0]["hash"]
            with store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='holdout'")
            with self.assertRaisesRegex(ValueError,"Training scope"):
                audit(store,notes)
