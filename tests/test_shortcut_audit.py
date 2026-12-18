from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from dashboard import Store, shortcut_summary
from recognition_demo import png
from reviewed_dataset import save, snapshot
from shortcut_audit import audit, measure, surroundings, appearance_pairs, coat_features


class ShortcutTest(TestCase):
    def test_coat_features_pose_and_illumination(self):
        def describe(values):
            return coat_features([x for v in values for x in (v,255-v,v+6,249-v,v+3,252-v)])
        first = describe(range(64))
        flip = describe([8*y+7-x for y in range(8) for x in range(8)])
        self.assertEqual(first, flip)
        reverse = describe(reversed(range(64)))
        self.assertNotEqual(first["strip_rgb"], reverse["strip_rgb"])
        self.assertEqual(first["sorted_rgb"], reverse["sorted_rgb"])
        brighter = describe(range(5,69))
        for key in ("contrast","chroma"):
            self.assertEqual(first[key], brighter[key])
        with self.assertRaises(ValueError):
            coat_features([1,2,3])

    def test_appearance_time_boundary_ties_and_equal_receipt_weights(self):
        def row(session,label,stamp,value,day="2026-12-15"):
            return dict(session=session,label=label,stamp=stamp,day=day,camera=13,
                        grid=[value],color=[1],center=[value])
        rows = [row("a","Cosmo",0,0),row("b","Cosmo",3600,1),row("b","Nova",3600,2),
                row("b","Rowan",3600,0),row("c","Cosmo",3599,0),row("c","Nova",3599,1)]
        result = appearance_pairs(rows)
        self.assertEqual(result["apart"]["overall"],dict(comparisons=1,grid=.5,color=.5,center=.5))
        self.assertEqual(result["near"]["overall"]["comparisons"],5)
        self.assertEqual(result["near"]["overall"]["color"],.5)
        self.assertIsNone(result["different_days"]["overall"]["grid"])
        rows = rows[:1]+[row("z","Cosmo",3600,1,"2026-12-16"),row("z","Rowan",3600,3,"2026-12-16")]
        self.assertEqual(appearance_pairs(rows)["different_days"]["overall"]["grid"],1)
        rows.append(rows[-1])
        self.assertEqual(appearance_pairs(rows)["different_days"]["overall"]["comparisons"],0)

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

    @patch("shortcut_audit.features",return_value=([20,235,40,215,60,195]*64,None))
    def test_only_training_statistics_and_stale_review_signal(self,extract):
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
            extract.assert_called_once_with(store.crops.image(first))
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
            self.assertEqual(summary["appearance"][0]["overall"]["scores"],[None]*3)
            result["appearance"]["near"]["overall"]["grid"] = "invalid"
            save(Path(folder)/"shortcut-summary.json",result)
            self.assertIsNone(shortcut_summary(store))
            result.pop("appearance")
            save(Path(folder)/"shortcut-summary.json",result)
            self.assertEqual(shortcut_summary(store)["appearance"],[])
            store.crops.edit(first,"Rowan",1,"2026-12-06T00:00:00Z")
            self.assertTrue(shortcut_summary(store)["newer_reviews"])
            with self.assertRaisesRegex(ValueError,"Review changed"):
                audit(store,manifest,report)

    @skipUnless(find_spec("PIL"),"Pillow needed")
    def test_grid_uses_verified_pixels_on_the_same_eligible_receipts(self):
        with TemporaryDirectory() as folder:
            store = Store(Path(folder)/"db")
            day = "2026-12-15"
            for label,session,shade,hour in (("Nova","one",10,11),("Nova","two",12,12),
                                              ("Cosmo","two",200,12)):
                meta = dict(origin="instar-manual",source="approved-recording",track=label,
                            session=session,channel=13,frame_size=[300,200],
                            box=[220,20,290,110] if label=="Nova" else [10,20,80,110],
                            captured_utc=f"{day}T{hour}:00:00Z",timestamp_basis="received")
                key,_ = store.crops.add(png((shade,40,60)),meta,100000,0)
                store.crops.edit(key,label,0,"2026-12-15T20:00:00Z")
            manifest = snapshot(store,{day:"train"},"America/Denver")
            report = dict(dataset_version=manifest["dataset_version"],final=False,repeated_training={})
            result = audit(store,manifest,report)
            self.assertEqual(result["appearance"]["apart"]["overall"],
                             dict(comparisons=1,grid=1,color=1,center=1))
            coat = result["coat_comparison"]["apart"]["overall"]
            self.assertEqual((coat["comparisons"],coat["sorted_rgb"],coat["contrast"]), (1,1,.5))
            with store.connect() as db:
                db.execute("UPDATE crops SET image=? WHERE id=?",(png((1,2,3)),key))
            with self.assertRaisesRegex(ValueError,"crop changed"):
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
