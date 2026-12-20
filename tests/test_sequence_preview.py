import json
from pathlib import Path
import tempfile
from unittest import TestCase

from browser_sequence import summarize
from recognition import digest
from sequence_preview import load, next_delay, packet, timeline


class SequencePreviewTest(TestCase):
    def setUp(self):
        self.frames=[dict(ms=100+i*200,detections=[dict(name="Newton",box=[320,180,640,360],
                     track=7,blocked=False)] if i>1 else []) for i in range(12)]
        self.index=dict(size=[1280,720],frames=[dict(ms=f["ms"]) for f in self.frames])
        self.rows=timeline(self.index,self.frames)

    def test_latest_and_loop(self):
        def sample(ms):
            return packet(self.rows,"epoch",1000,ms)
        a=sample(505)
        self.assertTrue(a["simulated"])
        self.assertEqual(a["tracks"],[dict(name="Newton",id="7",box=[.25,.25,.25,.25])])
        self.assertEqual(a["frame_ms"],1400)
        self.assertEqual(next_delay(self.rows,1000,590,json.dumps(a)),.01)
        self.assertEqual(next_delay(self.rows,1000,710,json.dumps(a)),.001)
        self.assertEqual(sample(2399)["seq"],11)
        self.assertEqual(sample(2400)["tracks"],[])
        self.assertEqual(sample(2799)["seq"],12)
        self.assertNotEqual(sample(2800)["epoch"],a["epoch"])
        self.assertEqual(sample(2800)["epoch_ms"],3800)
        self.assertEqual(sample(2800)["seq"],0)
        self.assertEqual(sample(2800)["tracks"],[])

    def test_blocked_and_misaligned(self):
        self.frames[2]["detections"][0]["blocked"]=True
        with self.assertRaises(ValueError):
            timeline(self.index,self.frames)
        self.frames[2]["detections"]=[]
        self.frames[2]["ms"]+=1
        with self.assertRaises(ValueError):
            timeline(self.index,self.frames)

    def test_only_registered_training_run(self):
        from test_clip_review import fixture
        from sequence_identity import project
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            store,key=fixture(root)
            (root/"config.json").write_text(json.dumps(dict(database=store.path.name)))
            path=root/"report.json"
            with store.connect() as db:
                index=json.loads(db.execute("SELECT manifest FROM clip_index").fetchone()[0])
                data=dict(index=digest(index),frames=self.frames,model="demo",session=key)
                run=data|dict(frames=project(self.frames))
                db.execute("INSERT INTO clip_runs VALUES (?,?)",(key,json.dumps(run|dict(checksum=digest(run)))))
            def write(report):
                path.write_text(json.dumps(report|dict(checksum=digest(report))))
            write(data)
            self.assertEqual(load(path,root),self.rows)
            write(data|dict(model="changed"))
            with self.assertRaises(ValueError):
                load(path,root)
            write(data)
            with store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='holdout'")
            with self.assertRaises(ValueError):
                load(path,root)

    def test_measurement_rejects_stale_ink(self):
        paints=[dict(seq=i,age=10,tags=[["Newton",[480,180]]] if ts else [])
                for i,(_,ts) in enumerate(self.rows)]
        self.assertEqual(summarize(paints,self.rows,[1280,720])["pointer_px"],[0,0])
        paints[-1]["tags"]=paints[-2]["tags"]
        with self.assertRaises(ValueError):
            summarize(paints,self.rows,[1280,720])
