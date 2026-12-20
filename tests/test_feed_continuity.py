import unittest
from PIL import Image
from continuity_replay import trial
from feed_continuity import Continuity


class ContinuityTest(unittest.TestCase):
    def test_repeat_and_reacquisition(self):
        images = [Image.new("RGB",(640,360),(v,v,v)) for v in (50,51,52,52,52,53,54,55)]
        self.assertEqual(sum(r["named"] for r in trial(images,False)),6)
        rows = trial(images)
        self.assertEqual([r["ids"] for r in rows],[[],[],[1],[],[],[],[],[2]])
        for r in rows[3:5]:
            self.assertEqual(r["interruption"],"repeat")
            self.assertFalse(r["published"])

    def test_large_view_change(self):
        images = [Image.new("RGB",(640,360),(v,v,v)) for v in (50,51,52,160,161,162,163)]
        rows = trial(images)
        self.assertEqual(rows[3]["interruption"],"view")
        self.assertEqual([r["ids"] for r in rows],[[],[],[1],[],[],[],[2]])

    def test_small_motion(self):
        guard = Continuity()
        image = Image.new("RGB",(64,36))
        self.assertIsNone(guard.observe(image))
        image.paste("white",(0,0,10,10))
        self.assertIsNone(guard.observe(image))

    def test_covered_region_stays_blocked_until_clear(self):
        guard = Continuity()
        image = Image.new("RGB",(640,360),"grey")
        guard.observe(image)
        image.paste("black",(120,130,290,340))
        self.assertEqual(guard.observe(image,[(120,130,290,340)]),"covered")
        image.paste("white",(10,10,90,90))
        self.assertEqual(guard.observe(image),"covered")
        image.paste("grey",(120,130,290,340))
        self.assertIsNone(guard.observe(image))

    def test_uniform_exposure_requires_detail(self):
        guard = Continuity()
        image = Image.new("RGB",(64,36),"grey")
        image.paste("black",(10,10,32,32))
        guard.observe(image)
        self.assertIsNone(guard.observe(image.point(lambda v:v+40)))
        self.assertEqual(guard.observe(Image.new("RGB",image.size,"white")),"view")
