from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch
from io import BytesIO

from background_probe import choose, clear, patches, REGIONS
from detector_dataset import labels


def sample(i, split="train", channel=13, boxes=()):
    key = f"{i:064x}"
    return dict(session=key, split=split, labels=labels(boxes,[1280,720]), size=[1280,720],
                receipt=f"instar-20261215T123456000000Z-{channel}-{key}.jpg")


class BackgroundTest(TestCase):
    def test_buffer_includes_partial_goats(self):
        for region in REGIONS.values():
            left,top,right,bottom = region
            for gap in (0,15,16,17):
                rows = labels([[left,top-32,left+30,top-gap]], [1280,720])
                self.assertEqual(clear(region,rows), gap >= 16)
            self.assertFalse(clear(region,labels([[0,0,1280,720]],[1280,720])))

    def test_different_verified_train_receipt_per_region(self):
        good = [sample(i) for i in range(5)]
        wrong = sample(6)
        wrong["size"] = [640,360]
        bad = [wrong, sample(7,"validation"), sample(8,"holdout"), sample(9,channel=12),
               sample(10,boxes=[[0,0,1280,720]])]
        self.assertEqual(choose(bad),{})
        self.assertEqual(len(choose(good[:1])),1)
        selected = choose(bad+good)
        self.assertEqual(set(selected.values()), set(REGIONS))
        self.assertEqual(selected,choose(good))

    @skipUnless(find_spec("PIL"), "Pillow required")
    def test_checks_only_train_and_rejects_changed_boxes(self):
        from PIL import Image
        buf = BytesIO()
        Image.new("RGB",(1280,720)).save(buf,"JPEG")
        manifest = {"samples":[sample(1,"validation"),sample(2)]}
        with patch("background_probe.examples",return_value=[(buf.getvalue(),[])]) as checked:
            (key,name,image), = patches(None,manifest)
            checked.assert_called_once_with(None,manifest,"train")
            self.assertEqual(key,sample(2)["session"])
            x,y,r,b = REGIONS[name]
            self.assertEqual(image.size,(r-x,b-y))
        with patch("background_probe.examples",return_value=[(b"",[[0,.5,.5,1,1]])]):
            with self.assertRaisesRegex(ValueError,"contains"):
                list(patches(None,manifest))
