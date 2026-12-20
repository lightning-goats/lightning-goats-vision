from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from clip_pair import align,compare,proposals
from clip_sensitivity import scenarios
from test_clip_metrics import synthetic_run,BOX
from test_clip_review import fixture


class Pairs(TestCase):
    def test_align_requires_unique_box_and_timestamp(self):
        sample=dict(ms=100,detections=[dict(box=[100,120,300,240])])
        items=proposals(sample,(1920,1080))
        tag=dict(name="Newton",box=[50/960,60/540,100/960,60/540])
        packet=dict(ms=100,simulated=True,frame_ms=100,tracks=[tag])
        self.assertEqual(align(sample,items,packet)["detections"][0]["name"],"Newton")
        for change in (dict(frame_ms=101),dict(simulated=False),dict(tracks=[tag,tag]),
                       dict(tracks=[dict(tag,box=[0,0,.1,.2])])):
            with self.assertRaises(ValueError):
                align(sample,items,packet|change)
        with self.assertRaises(ValueError):
            align(dict(sample,detections=sample["detections"]*2),items*2,packet)

    def test_change_to_unnamed_preserves_detection_and_notes(self):
        with TemporaryDirectory() as tmp:
            store,key=fixture(Path(tmp))
            index,run=synthetic_run(store,key)
            notes=dict(session=key,frames=[dict(ms=f["ms"],hash=f["hash"],crossing=False,targets=[
                dict(name="Dexter",box=BOX,uncertain=False,motion="still",visibility="clear")])
                for f in index["frames"]])
            edits=scenarios(store,key,index,notes)
            baseline=run["frames"]
            fixed=deepcopy(baseline)
            fixed[0]["detections"][0]["name"]=None
            frames=dict(baseline=baseline,fixed=fixed)
            result=compare(key,index,edits,frames)
            self.assertEqual(result["differences"],[dict(frame=0,detection=0,before="Dexter",after=None)])
            a,b=[result["results"][k]["inclusive"] for k in ("baseline","fixed")]
            self.assertEqual(a["detections"],b["detections"])
            self.assertEqual(a["review_digest"],b["review_digest"])
            self.assertEqual(b["conditions"]["clear_still"]["withheld"],1)
            fixed[0]["detections"][0]["box"][0]+=1
            with self.assertRaises(ValueError):
                compare(key,index,edits,frames)
            with self.assertRaises(ValueError):
                scenarios(store,key,index,dict(notes,session="changed"))

    def test_saved_pair_needs_latest_complete_review_and_training_scope(self):
        from clip_rescore import rescore
        from clip_review import frame
        from recognition import digest
        from test_clip_metrics import mark
        with TemporaryDirectory() as tmp:
            store,key=fixture(Path(tmp))
            _,run=synthetic_run(store,key)
            sequence=dict(run,model="test")
            pair=dict(source=digest(sequence),model="test",index=run["index"],rule="agreement",
                      frames=dict(baseline=run["frames"],fixed=deepcopy(run["frames"])))
            pair["frames"]["fixed"][0]["detections"][0]["name"]=None
            for i in range(11):
                mark(store,key,i)
            self.assertEqual(rescore(store,sequence,pair),dict(total=12,pending=[11]))
            mark(store,key,11)
            first=rescore(store,sequence,pair)
            self.assertEqual(first["results"]["fixed"]["reviewed"]["overall"]["correct"],8)
            mark(store,key,0)
            self.assertNotEqual(first["review"],rescore(store,sequence,pair)["review"])
            with self.assertRaises(ValueError):
                rescore(store,sequence,pair|dict(model="other"))
            old=frame(store,key,0)[1]
            frame(store,key,0,edit=dict(revision=old["revision"],hash=old["hash"],boxes=[]))
            self.assertEqual(rescore(store,sequence,pair)["pending"],[0])
            with store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='holdout'")
            with self.assertRaises(ValueError):
                rescore(store,sequence,pair)
