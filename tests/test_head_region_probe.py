from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from head_region_probe import compare, features, selection
from recognition import NAMES


class RegionTest(TestCase):
    def test_bounded_stable_strata_and_no_evaluation_days(self):
        rows = [dict(id=str(i), day=str(i // 9), label="Nova", split="train") for i in range(18)]
        self.assertEqual(len(selection(rows)), 12)
        self.assertEqual(selection(rows), selection(rows[::-1]))
        with self.assertRaises(ValueError):
            selection(rows + [dict(split="validation")])

    def test_missing_annotation_and_image_mismatch(self):
        rows = [dict(id="a", day="1", label="Nova", split="train")]
        read = Mock(return_value=b"changed")
        with self.assertRaisesRegex(ValueError, "every selected"):
            compare(rows, {}, read, Mock())
        read.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Changed"):
            compare(rows, {"a":[0,0,5,5]}, read, Mock())

    @skipUnless(find_spec("numpy") and find_spec("PIL"), "Requires numerical image libraries")
    def test_same_cross_day_population_and_bounded_regions(self):
        from PIL import Image
        images, rows, boxes = {}, [], {}
        for i, name in enumerate(NAMES):
            for day in range(3):
                out = BytesIO()
                Image.new("RGB", (20,20), (40*i,10,day)).save(out, format="PNG")
                key = sha256(out.getvalue()).hexdigest()
                rows.append(dict(id=key, session=key, day=str(day), label=name, split="train"))
                if day:
                    images[key] = out.getvalue()
                boxes[key] = [1,1,18,19] if day else None
        report = compare(rows, boxes, images.__getitem__, Mock())
        self.assertEqual(report["support"], dict.fromkeys(NAMES, 2))
        self.assertEqual(set(report["scores"]), {"whole","head","fused"})
        self.assertIn("confusion", report["scores"]["fused"]["reviews"]["3"])
        for method in report["scores"].values():
            self.assertEqual(method["trials"][0]["correct"], 10)
        for bad in ([1,1,21,19], [1,1,1,19], [True,1,18,19]):
            with self.assertRaises(ValueError):
                features(images[key], bad)
