from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from head_location import compare, fit, overlaps, windows


@skipUnless(find_spec("numpy") and find_spec("PIL"), "Requires numerical image libraries")
class LocationTest(TestCase):
    def scene(self, i):
        from PIL import Image
        out = BytesIO()
        image = Image.new("L", (96,64), i)
        image.paste(200, (0,0,24,24))
        image.save(out, format="PNG")
        return out.getvalue()

    def test_candidates_and_overlap(self):
        import numpy as np
        regions, location, patch = windows(self.scene(0))
        self.assertTrue((regions[:,:2]>=0).all())
        self.assertTrue((regions[:,2:]<=[96,64]).all())
        self.assertEqual(len(regions), len(location))
        self.assertEqual(patch.shape,(len(regions),72))
        self.assertTrue(np.isfinite(patch).all())
        self.assertEqual(overlaps(regions,[0,0,24,24],(96,64)).max(),1.)
        self.assertEqual(overlaps(regions,None,(96,64)).max(),0.)
        with self.assertRaises(ValueError):
            overlaps(regions,[0,0,97,2],(96,64))
        with self.assertRaises(ValueError):
            fit(patch,np.zeros(len(patch)))

    def test_query_annotations_cannot_affect_same_day_model_or_predictions(self):
        images, boxes, rows = {},{},[]
        for i in range(6):
            raw = self.scene(i)
            key = sha256(raw).hexdigest()
            images[key] = raw
            rows.append(dict(id=key,day=str(i//2),label="Nova",split="train"))
            boxes[key] = None if i%2 else [0,0,24,24]
        first = compare(rows,boxes,images.__getitem__,Mock())
        self.assertEqual(first["summary"]["mined"]["visible"],3)
        self.assertEqual(first["summary"]["combined"]["visible"],3)
        self.assertEqual(first["summary"]["combined"]["unclear"],3)
        boxes[rows[0]["id"]] = None
        second = compare(rows,boxes,images.__getitem__,Mock())
        self.assertEqual(first["models"]["0"],second["models"]["0"])
        self.assertNotEqual(first["models"]["1"],second["models"]["1"])
        def day_zero(report):
            return [(p["score"],p["box"]) for p in report["predictions"] if p["day"]=="0"]
        self.assertEqual(day_zero(first),day_zero(second))
        rows[0]["split"] = "holdout"
        with self.assertRaises(ValueError):
            compare(rows,boxes,images.__getitem__,Mock())

    def test_independent_reference_pool(self):
        from head_location import eligible, locate
        images, boxes, rows = {}, {}, []
        for i in range(7):
            raw = self.scene(i)
            key = sha256(raw).hexdigest()
            images[key] = raw
            rows.append(dict(id=key, day=str(i//2), split="train", session=str(i),
                             related_group=str(i)))
            boxes[key] = [0,0,24,24]
        rows[2]["session"] = "0"
        rows[3]["related_group"] = "0"
        refs = set(images) - {rows[6]["id"]}
        query = {rows[0]["id"]}
        self.assertEqual(eligible(rows, "0", refs, query), [4,5])
        def run():
            return locate(rows, boxes, images.__getitem__, Mock(),
                          references=refs, queries=query | {rows[6]["id"]})
        a = run()
        boxes[rows[6]["id"]] = None
        self.assertEqual(a["models"], run()["models"])
        self.assertEqual(len(a["predictions"]), 4)
        rows[0]["split"] = "validation"
        with self.assertRaises(ValueError):
            run()

    def test_reflection_preserves_bins_and_reverses_orientation(self):
        from head_location import align_patches
        import numpy as np
        patches = np.arange(216).reshape(3, 72)
        boxes = np.array([[0,0,8,8],[4,0,12,8],[8,0,16,8]])
        result = align_patches(patches, boxes, 16)
        np.testing.assert_array_equal(result[:2], patches[:2])
        np.testing.assert_array_equal(result[2,:8], patches[2,[16,23,22,21,20,19,18,17]])
        np.testing.assert_array_equal(align_patches(result, boxes, 16), patches)
        np.testing.assert_array_equal(align_patches(patches[:1], boxes[:1], 16), patches[:1])

    def test_validation_excludes_related_images_before_read(self):
        from head_location import locate
        rows = [dict(id="a", day="1", session="s", related_group="x", split="train"),
                dict(id="b", day="2", session="t", related_group="x", split="validation")]
        read = Mock()
        for split in ("validation", "holdout"):
            rows[1]["split"] = split
            with self.assertRaises(ValueError):
                locate(rows, {"a":None,"b":None}, read, Mock(), validation=True,
                       references={"a"}, queries={"b"})
        read.assert_not_called()
