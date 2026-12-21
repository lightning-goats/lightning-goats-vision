from dataclasses import dataclass
from unittest import TestCase
from unittest.mock import Mock
from PIL import Image

from recording_probe import edge_boxes


@dataclass(frozen=True)
class Proposal:
    box: tuple
    score: float=.6


class LeftClip(TestCase):
    def test_only_original_edges_allowed(self):
        detector=Mock()
        detector.detect.return_value=[Proposal(b) for b in [
            (0,340,200,640),(5,2,160,80),(240,70,638,300),(3,3,637,330)]]
        image=Image.new("RGB",(1280,720))
        image.putpixel((0,80),(5,7,11))
        items,n=edge_boxes(detector,image)
        tile=detector.detect.call_args.args[0]
        self.assertEqual(tile.size,(640,640))
        self.assertEqual(tile.getpixel((0,0)),(5,7,11))
        self.assertEqual(n,2)
        self.assertEqual(items,[Proposal((0,420,200,720)),Proposal((3,83,637,410))])
        with self.assertRaises(ValueError):
            edge_boxes(detector,tile)

    def test_pair_suppression_timing_and_breaks(self):
        from left_compare import merge,summarize,LEFT
        from copy import deepcopy
        index=dict(size=[1280,720],frames=[dict(ms=100+200*i,hash=str(i)) for i in range(12)])
        target=dict(box=[0,400,180,718],score=.6,appearance=[.3]*27)
        base=dict(status="measured",hz=5,threshold=.4,frame_size=index["size"],detector="test",
                  source="clip",proposal_floor=.2,frames=[
                      dict(timestamp=f["ms"]/1000,items=[target] if i==2 else [])
                      for i,f in enumerate(index["frames"])])
        crop=deepcopy(base)
        crop["region"]=list(LEFT)
        for i,f in enumerate(crop["frames"]):
            f["items"]=[target] if i<5 or i>8 else []
        notes=dict(frames=[dict(index=2,hash="2",ms=500,box=target["box"])])
        combined=merge(base,crop,index)
        r=summarize(combined,notes,index)
        import json
        from recognition import digest
        self.assertEqual(digest(r),digest(json.loads(json.dumps(r))))
        self.assertEqual((r["proposals"],r["longest"],r["hits"]),(8,5,[2]))
        self.assertEqual(summarize(base,notes,index)["longest"],1)
        with self.assertRaises(ValueError):
            merge(base,crop|dict(source="other"),index)
        crop["frames"][1]["timestamp"]+=.002
        with self.assertRaises(ValueError):
            merge(base,crop,index)
        notes["frames"][0]["hash"]="changed"
        with self.assertRaises(ValueError):
            summarize(combined,notes,index)

    def test_border_votes_are_a_separate_veto(self):
        from sequence_identity import associate
        item=dict(box=[0,400,180,718],appearance=[.3]*27)
        trace=dict(frame_size=[1280,720],frames=[
            dict(timestamp=i*.2,items=[item]) for i in range(6)])
        predictions=[dict(ridge=("Nova","ref",.7))]*6
        self.assertEqual(associate(trace,predictions)[-1]["detections"][0]["name"],"Nova")
        strict=associate(trace,predictions,edge_px=2)
        self.assertTrue(all(r["detections"][0]["name"] is None for r in strict))

    def test_private_variant_never_changes_baseline(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from clip_review import playback
        from test_clip_review import fixture
        from recognition import digest
        from sequence_identity import register
        from left_playback import publish
        import json
        with TemporaryDirectory() as tmp:
            store,key=fixture(Path(tmp))
            with store.connect() as db:
                index=json.loads(db.execute("SELECT manifest FROM clip_index").fetchone()[0])
            frames=[dict(ms=f["ms"],detections=[]) for f in index["frames"]]
            baseline=dict(session=key,index=digest(index),model="fixture",frames=frames,
                          timestamp="test",revision="demo")
            register(store,key,index,baseline)
            old=playback(store)
            trace=dict(source=key,region="full-plus-left")
            pair=dict(index=digest(index),trace=trace)
            trial=baseline|dict(scope="offline-left-comparison",comparison=digest(pair),trace=digest(trace))
            publish(store,trial,pair)
            self.assertEqual(playback(store)[0],old[0])
            self.assertEqual(playback(store)[1]["trial"],"left")
            with self.assertRaises(ValueError):
                publish(store,trial|dict(model="changed"),pair)
            with store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='holdout'")
            self.assertEqual(playback(store),[])
