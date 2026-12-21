import unittest

from sequence_identity import NAMES, associate, project, select, validate
from tracking_replay import scenarios


class SequenceTest(unittest.TestCase):
    def test_reference_exclusion(self):
        rows = [dict(split="train", session=n, label=n, day="old", related_group=n)
                for n in NAMES]
        query = dict(rows[0], session="clip", day="today", related_group="shared")
        gallery = rows + [query, dict(rows[1], day="today"), dict(rows[2], related_group="shared")]
        manifest = dict(samples=[query])
        self.assertEqual(select(gallery, manifest, "clip", "today"), list(range(5)))
        with self.assertRaises(ValueError):
            select(gallery[1:], manifest, "clip", "today")
        query["split"] = "holdout"
        with self.assertRaises(ValueError):
            select(rows, manifest, "clip", "today")

    def test_sequences(self):
        for case, sequence in scenarios().items():
            frames, predictions, expected = [], [], []
            for i, (epoch, points) in enumerate(sequence):
                items = []
                for name, detection in points:
                    items.append(dict(box=list(detection.box), score=.9,
                                      appearance=list(detection.appearance)*27))
                    predictions.append(dict(ridge=(name, "fixture", .5)))
                    expected.append(name)
                frames.append(dict(timestamp=.1+i*.2, items=items, epoch=epoch))
            trace = dict(status="measured", hz=5, threshold=.4, frame_size=[800,450], frames=frames)
            index = dict(size=[800,450], frames=[dict(ms=100+200*i) for i in range(20)])
            validate(trace, index)
            result = associate(trace, predictions)
            shown = [d["name"] for f in project(result) for d in f["detections"]]
            self.assertTrue(any(shown), case)
            self.assertTrue(all(n in (None, truth) for n, truth in zip(shown, expected, strict=True)), case)
            self.assertFalse(any(d["name"] for f in result for d in f["detections"] if d["blocked"]))
            if case == "camera-cut":
                self.assertFalse(any(d["name"] for f in result[10:12] for d in f["detections"]))
            with self.assertRaises(ValueError):
                associate(trace, predictions[:-1])
            index["frames"][0]["ms"] += 1
            with self.assertRaises(ValueError):
                validate(trace, index)
            index["frames"][0]["ms"] -= 1
            frames[0]["items"][0]["box"][0] = -1
            with self.assertRaises(ValueError):
                validate(trace, index)

    def test_historical_gallery_requires_exact_revisions(self):
        from sequence_identity import frozen_replay
        item=dict(id="a",revision=1,split="train")
        original=dict(samples=[item],schema=1)
        newer=dict(original,samples=[dict(item,id="b"),item])
        self.assertTrue(frozen_replay(original,newer))
        for change in (dict(revision=2),dict(split="holdout"),dict(id="b")):
            self.assertFalse(frozen_replay(original,dict(original,samples=[item|change])))
        self.assertFalse(frozen_replay(original,dict(newer,schema=2)))
