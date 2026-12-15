from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from dashboard import Store, shortcut_summary
from recognition_demo import png
from reviewed_dataset import save, snapshot
from shortcut_audit import audit, measure, surroundings


class ShortcutTest(TestCase):
    def test_match_requires_other_receipt_same_profile_and_distractor(self):
        def item(label,session,x,camera=13):
            return dict(label=label,session=session,center=(x,.1),surroundings=None,
                        camera=camera,day="2026-12-15",hour=10,third="left")
        rows = [item("Cosmo","a",.1),item("Cosmo","b",.1),item("Rowan","b",.3),
                item("Cosmo","c",.1,11),item("Dexter","c",.1,11)]
        result = measure(rows)["matched"]
        self.assertEqual(result["center"],{"comparisons":1,"closer_fraction":1})
        self.assertIsNone(result["surroundings"]["closer_fraction"])
        rows[2]["center"] = (.1,.1)
        self.assertEqual(measure(rows)["matched"]["center"]["closer_fraction"],.5)

    @skipUnless(find_spec("PIL"),"Pillow needed")
    def test_ignore_padded_target_and_clipped_context(self):
        from PIL import Image
        image = Image.new("RGB",(100,100),(20,40,60))
        image.paste((250,250,250),(0,0,52,52))
        data = BytesIO()
        image.save(data,"PNG")
        meta = dict(context_box=[0,0,200,200],crop_box=[0,0,100,100])
        self.assertEqual(surroundings(data.getvalue(),meta),[20,40,60])
        self.assertIsNone(surroundings(data.getvalue(),meta | {"crop_box":[0,0,200,200]}))

    def test_only_training_statistics_and_stale_review_signal(self):
        with TemporaryDirectory() as folder:
            store = Store(Path(folder)/"db")
            days = {}
            for i,role in enumerate(("train","validation","holdout")):
                day = f"2026-12-0{i+1}"
                days[day] = role
                stamp = day+"T18:10:00Z"
                meta = dict(origin="instar-manual",source="approved-recording",track="one",
                            session=day,channel=13,frame_size=[300,200],box=[220,20,290,110],
                            captured_utc=stamp,timestamp_basis="received")
                key,_ = store.crops.add(png((20+i,40,60)),meta,100000,0)
                store.crops.edit(key,"Cosmo",0,"2026-12-05T00:00:00Z")
                if not i:
                    first = key
            manifest = snapshot(store,days,"America/Denver")
            report = dict(dataset_version=manifest["dataset_version"],final=False,repeated_training={})
            with store.connect() as db:
                for row in manifest["samples"]:
                    if row["split"] != "train":
                        db.execute("UPDATE crops SET provenance='{}' WHERE id=?",(row["id"],))
            result = audit(store,manifest,report)
            self.assertEqual(result["samples"],1)
            self.assertEqual(result["per_goat"]["Cosmo"]["hours"],{"11":1})
            self.assertEqual(audit(store,manifest,report | {"repeated_training":{first:"earlier"}})["samples"],0)
            with self.assertRaises(ValueError):
                audit(store,manifest,report | {"final":True})
            save(Path(folder)/"shortcut-summary.json",result)
            summary = shortcut_summary(store)
            self.assertFalse(summary["newer_reviews"])
            self.assertEqual(summary["rows"][0]["thirds"],[0,0,1])
            self.assertNotIn(first,str(summary))
            store.crops.edit(first,"Rowan",1,"2026-12-06T00:00:00Z")
            self.assertTrue(shortcut_summary(store)["newer_reviews"])
            with self.assertRaisesRegex(ValueError,"Review changed"):
                audit(store,manifest,report)

    def test_membership_changes_and_equal_timestamps(self):
        with TemporaryDirectory() as folder:
            store = Store(Path(folder)/"db")
            days = {"2026-12-15":"train","2026-12-16":"validation","2026-12-17":"holdout"}
            stamp = "2026-12-15T18:00:00Z"
            def add(i,session,day):
                meta = dict(source="approved-recording",session=session,track=str(i),
                            captured_utc=day+"T18:00:00Z")
                key,_ = store.crops.add(png((i,30,60)),meta,100000,0)
                store.crops.edit(key,"Nova",0,stamp)
                return key
            keep = add(1,"single","2026-12-15")
            add(2,"pair","2026-12-15")
            validation = add(3,"validation","2026-12-16")
            held = add(4,"held","2026-12-17")
            def refresh():
                data = snapshot(store,days,"America/Denver")
                similarity = dict(dataset_version=data["dataset_version"],final=False,repeated_training={})
                result = audit(store,data,similarity)
                save(Path(folder)/"shortcut-summary.json",result)
                return data,similarity
            def stale():
                return shortcut_summary(store)["newer_reviews"]
            data,similarity = refresh()
            self.assertFalse(stale())
            for key in (held,validation):
                store.crops.edit(key,"Dexter",1,"2026-12-19T00:00:00Z")
            self.assertFalse(stale())
            other = add(5,"pair","2026-12-15")
            self.assertTrue(stale())
            with self.assertRaisesRegex(ValueError,"Review changed"):
                audit(store,data,similarity)
            refresh()
            self.assertFalse(stale())
            store.crops.edit(other,"Defer",1,stamp)
            self.assertTrue(stale())
            refresh()
            self.assertFalse(stale())
            store.crops.edit(keep,"Nova",1,stamp)
            self.assertTrue(stale())
            refresh()
            store.crops.edit(keep,None,2,stamp,undo=True)
            self.assertTrue(stale())
            refresh()
            with store.connect() as db:
                db.execute("UPDATE dataset_roles SET split='holdout' WHERE kind='day' AND identifier='2026-12-15'")
            self.assertTrue(stale())
