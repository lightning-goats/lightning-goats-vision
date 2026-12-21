from unittest import TestCase
from draft_crops import validate


class DraftCropTest(TestCase):
    def test_overlap_excludes_containment(self):
        b = [0,0,100,100]
        for other in ([10,10,40,45],[0,0,300,300],[65,0,165,100]):
            with self.assertRaises(ValueError):
                validate({"box":b},[b],[other])
        validate({"box":b},[b],[[100,0,200,100]])

    def test_exact_box_and_hint(self):
        b = [0,0,100,100]
        for request in (dict(box=[1,1,100,100]),dict(box=b,name="Cosmo"),
                        dict(box=b,name="not approved",cue="x"),dict(box=b,conditions=["training"])):
            with self.assertRaises(ValueError):
                validate(request,[b],[])
        validate(dict(box=b,name="Nova",cue="White markings",conditions=["far"]),[b],[])

    def test_dry_run_and_eligibility(self):
        from browser_drafts import fixture
        from draft_crops import run
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            store,_,drafts = fixture(Path(tmp),8790)
            def request(i):
                return dict(source=drafts[i]["source"],box=drafts[i]["targets"][0],
                            name="Nova",cue="White markings",conditions=["front"])
            def keys():
                with store.connect() as db:
                    return [x[0] for x in db.execute("SELECT id FROM crops")]
            run(store,[request(0)],lambda:None)
            self.assertEqual(keys(),[])
            with self.assertRaises(KeyError):
                run(store,[request(2)],lambda:None,apply=True)
            before = store.crops.export()["samples"]
            run(store,[request(0)],lambda:None,apply=True)
            self.assertEqual(len(keys()),1)
            item = store.crops.review(keys()[0])
            self.assertEqual(item["visual_suggestion"]["name"],"Nova")
            self.assertEqual(item["revision"],0)
            self.assertIsNone(item["label"])
            self.assertEqual(before,store.crops.export()["samples"])

    def test_missed_crop_without_draft_requires_unreviewed_training_miss(self):
        from browser_drafts import fixture
        from draft_crops import run
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            store,_,drafts=fixture(root,8790)
            (root/"scene-drafts.json").unlink()
            request=dict(source=drafts[0]["source"],box=[0,40,224,180],conditions=["partial"])
            def add(**override):
                run(store,[request|override],lambda:None,apply=True,misses=True)
            for change in (dict(box=[0,0,1281,30]),dict(box=[0,0,15,11]),dict(name="Nova")):
                with self.assertRaises(ValueError):
                    add(**change)
            with self.assertRaises(KeyError):
                add(source=drafts[2]["source"])
            add()
            with self.assertRaises(ValueError):
                add()
            with store.connect() as db:
                self.assertEqual(tuple(db.execute("SELECT revision,label FROM crops").fetchone()),(0,None))
                self.assertFalse(db.execute("SELECT 1 FROM visual_suggestions").fetchone())
                db.execute("UPDATE snapshot_runs SET report=json_set(report,'$.proposals',1)")
            with self.assertRaises(KeyError):
                add(source=drafts[1]["source"])
