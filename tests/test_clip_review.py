import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image
from dashboard import Store,dispatch
from reviewed_dataset import ensure_roles
from prepare_clip import register


def fixture(root):
    store=Store(root/"demo.db",{"reserve_bytes":0})
    key="a"*64
    day="2026-12-21"
    (root/"recording-days.json").write_text(json.dumps({day:"train"}))
    with store.connect() as db:
        ensure_roles(db)
        db.executemany("INSERT INTO dataset_roles VALUES (?,?,'train')",[("session",key),("day",day)])
    images=((100+200*i,Image.new("RGB",(960,540),(40,100,i*12))) for i in range(12))
    register(store,key,day,[1280,720],images,lambda:None)
    return store,key


class ReviewTest(TestCase):
    def setUp(self):
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.store,key=fixture(Path(t.name))
        self.url="/api/clips/"+key+"/0"
        self.edit=dict(revision=0,hash=self.get()["hash"],boxes=[dict(name="Nova",box=[20,20,80,80])])

    def get(self):
        return json.loads(dispatch(self.store,"GET",self.url)[2])

    def post(self,edit):
        return dispatch(self.store,"POST",self.url,json.dumps(edit).encode())[0]

    def test_edit_conflict_and_reopen(self):
        self.assertEqual(self.post(self.edit),200)
        self.assertEqual(self.post(self.edit),409)
        self.store=Store(self.store.path)
        self.assertEqual(self.get()["boxes"],self.edit["boxes"])
        self.assertEqual(self.post(self.edit|dict(revision=1,boxes=[])),200)
        self.assertEqual(self.get()["revision"],2)
        self.assertEqual(self.store.crops.export()["samples"],[])
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM clip_edits").fetchone()[0],2)

    def test_bounds_and_expiry(self):
        for change in (dict(revision=True),dict(hash="wrong"),dict(boxes=self.edit["boxes"]*2),
                       dict(boxes=[dict(name="Nova",box=[0,0,1281,60])]),dict(boxes="")):
            self.assertEqual(self.post(self.edit|change),400)
        self.assertEqual(dispatch(self.store,"GET",self.url+"/image")[1],"image/jpeg")
        self.assertEqual(dispatch(self.store,"GET",self.url+"99")[0],400)
        path=next(self.store.path.parent.rglob("*.frames"))
        path.write_bytes(b"corrupt")
        self.assertEqual(self.post(self.edit),400)
        self.assertEqual(dispatch(self.store,"GET",self.url+"/image")[0],400)
        path.unlink()
        self.assertEqual(json.loads(dispatch(self.store,"GET","/api/clips")[2]),[])

    def test_calendar_change_hides_old_index(self):
        (self.store.path.parent/"recording-days.json").write_text('{"2026-12-21":"holdout"}')
        self.assertEqual(self.post(self.edit),400)
        self.assertEqual(dispatch(self.store,"GET",self.url+"/image")[0],400)
        self.assertEqual(json.loads(dispatch(self.store,"GET","/api/clips")[2]),[])

    def test_reserved(self):
        with self.store.connect() as db:
            db.execute("UPDATE dataset_roles SET split='holdout'")
        self.assertEqual(json.loads(dispatch(self.store,"GET","/api/clips")[2]),[])
        self.assertEqual(self.post(self.edit),400)
        self.assertEqual(dispatch(self.store,"GET",self.url+"/image")[0],400)

    def test_optional_conditions_are_validated_and_revisioned(self):
        b=self.edit["boxes"][0]
        for change in (dict(motion=True),dict(visibility="moving"),dict(motion=[]),dict(automatic=True)):
            self.assertEqual(self.post(self.edit|dict(boxes=[b|change])),400)
        self.edit["boxes"]=[b|dict(motion="still",visibility="occluded")]
        self.assertEqual(self.post(self.edit),200)
        self.assertEqual(self.get()["boxes"],self.edit["boxes"])
        self.assertEqual(self.post(self.edit),409)
        self.assertEqual(self.store.crops.export()["samples"],[])

    def test_read_only_playback(self):
        from test_clip_metrics import synthetic_run
        path="/api/clips/playback"
        key=self.url.split("/")[3]
        def get():
            return json.loads(dispatch(self.store,"GET",path)[2])
        self.assertEqual(get(),[])
        synthetic_run(self.store,key)
        self.assertEqual(get()[0]["frames"][0]["detections"][0]["name"],"Dexter")
        self.assertEqual(get()[0]["frames"][7]["detections"],[])
        self.assertEqual(dispatch(self.store,"POST",path,b"{}")[0],400)
        with self.store.connect() as db:
            db.execute("UPDATE dataset_roles SET split='holdout'")
        self.assertEqual(get(),[])
