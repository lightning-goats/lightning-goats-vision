import unittest
from importlib.util import find_spec

from rear_probe import compare, pack, restore


class RearProbeTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("PIL"),"Pillow required")
    def test_shadow_curve_preserves_geometry_and_original(self):
        from PIL import Image
        from rear_probe import lift_shadows
        image = Image.new("RGB",(120,80))
        image.putpixel((60,35),(0,64,255))
        lifted = lift_shadows(image)
        self.assertEqual(lifted.size,image.size)
        self.assertEqual(lifted.getpixel((60,35)),(0,128,255))
        self.assertEqual(image.getpixel((60,35)),(0,64,255))

    def test_coordinates_and_seam(self):
        self.assertEqual(restore([1,1,319,159]),[385,157,703,315])
        self.assertEqual(restore([1,161,319,319]),[577,157,895,315])
        for box in ([0,1,10,10],[1,159,10,161],[1,10,2,160],[1,160,10,200],[1,180,320,200]):
            self.assertIsNone(restore(box))

    @unittest.skipUnless(find_spec("PIL"),"Pillow required")
    def test_overlapping_panels_project_back_to_same_point(self):
        from PIL import Image
        frame = Image.new("RGB",(1280,720))
        frame.putpixel((650,200),(100,110,120))
        result = pack(frame)
        self.assertEqual(result.size,(320,320))
        for p in [(266,44),(74,204)]:
            self.assertEqual(result.getpixel(p),(100,110,120))
        with self.assertRaises(ValueError):
            pack(result)

    def test_cannot_steal_assigned_targets_or_count_same_target_twice(self):
        a,b,c = [[x,200,x+40,260] for x in (400,500,600)]
        original = [dict(box=a,score=.55)]
        candidates = [dict(box=a,score=.9),dict(box=b,score=.25),dict(box=b,score=.6),
                      dict(box=c,score=.3),dict(box=[710,190,750,210],score=.23)]
        strong = compare([a,b,c],original,candidates,.4)
        self.assertEqual(strong["original_hits"],1)
        self.assertEqual(strong["missing_in_panels"],2)
        self.assertEqual(strong["added"],[1])
        self.assertEqual(len(strong["extra"]),1)
        weak = compare([a,b,c],original,candidates,.2)
        self.assertEqual(weak["added"],[1,2])
        self.assertEqual(weak["small_added"],2)
        self.assertEqual(weak["extra_unmatched"],1)
        self.assertEqual(len(original),1)

    def test_summary_uses_fixed_baseline_and_does_not_add_duplicates(self):
        from rear_probe import summarize
        targets = [[400,200,450,260],[500,200,550,260]]
        base = [dict(box=targets[0],score=.45)]
        extra = [*base,dict(box=targets[1],score=.25)]
        frame = {"predictions":extra,"comparisons":{
            str(t):compare(targets,base,extra,t) for t in (.4,.2)}}
        report = summarize([frame,frame])
        self.assertEqual(report["0.4"]["hits"],2)
        self.assertEqual(report["0.2"]["hits"],4)
        self.assertEqual(report["0.2"]["suppressed"],2)
        self.assertEqual(report["0.2"]["small_added"],2)

    def test_empty_control_counts_each_extra_as_unmatched(self):
        row = compare([],[],[dict(box=[400,180,450,230],score=.5)],.4)
        self.assertEqual(row["extra_unmatched"],1)
        self.assertFalse(row["added"])

    def test_draft_rejects_duplicate_inconsistent_or_reserved(self):
        import sqlite3
        from contextlib import closing
        from rear_probe import run
        prefix = "abcdefff"
        draft = dict(source=prefix*8,targets=[],state="empty")
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE dataset_roles(kind,identifier,split)")
            db.execute("INSERT INTO dataset_roles VALUES('session',?,'holdout')",(draft["source"],))
            with self.assertRaisesRegex(ValueError,"training images"):
                run(db,[prefix],drafts=[draft])
            with self.assertRaisesRegex(ValueError,"Inconsistent"):
                run(db,[prefix],drafts=[draft|dict(state="complete")])
            with self.assertRaisesRegex(ValueError,"distinct"):
                run(db,[prefix,prefix],drafts=[draft])

    def test_seam_fragments_keep_separate_camera_coordinates(self):
        from rear_probe import project, PANELS, CENTER
        from types import SimpleNamespace
        def proposal(box):
            return SimpleNamespace(box=box,score=.7)
        crossing = proposal([10,150,50,190])
        kept,rejected = project([crossing],PANELS)
        self.assertFalse(kept)
        self.assertEqual(rejected[0]["parts"],[
            dict(panel=0,box=[394,306,434,316]),
            dict(panel=1,box=[586,156,626,186])])
        kept,rejected = project([crossing],(CENTER,))
        self.assertFalse(rejected)
        self.assertEqual(kept,[dict(box=[458,246,498,286],score=.7)])

    def test_packed_projection_matches_prior_rejections(self):
        from rear_probe import project, PANELS
        from types import SimpleNamespace
        for y in (0,1,110,140,159,160,161,299,300):
            for x in (0,1,299,300):
                box = [x,y,x+20,y+20]
                kept,rejected = project([SimpleNamespace(box=box,score=.5)],PANELS)
                self.assertEqual(len(kept)+len(rejected),1)
                self.assertEqual(kept[0]["box"] if kept else None,restore(box))
