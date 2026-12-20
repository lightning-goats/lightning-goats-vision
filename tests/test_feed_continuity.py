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

    def test_clock_and_small_luma_changes_rejected_only_when_requested(self):
        normal, strict = Continuity(), Continuity(near_freeze=True)
        for i in range(3):
            image = Image.new("RGB",(64,36),(85+i,85+i,85+i))
            image.paste("white",(0,0,10+i,3))
            self.assertIsNone(normal.observe(image))
            self.assertEqual(strict.observe(image),"quiet" if i else None)
        image.paste("white",(32,15,34,17))
        self.assertIsNone(strict.observe(image))

    def test_tracking_after_clock_freeze(self):
        frames = []
        for i in (0,1,2,2,2,2,3,4,5):
            image = Image.new("RGB",(640,360),"grey")
            image.paste("white",(300+i*20,130,360+i*20,200))
            image.paste("white",(0,0,20*len(frames)+10,30))
            frames.append(image)
        normal = trial(frames)
        strict = trial(frames,near_freeze=True)
        self.assertTrue(all(r["named"] for r in normal[2:]))
        self.assertEqual([i for i,r in enumerate(strict) if r["named"]],[2,8])
        self.assertNotEqual(strict[2]["ids"],strict[8]["ids"])
        for row in strict[3:6]:
            self.assertFalse(row["published"])
            self.assertEqual(row["interruption"],"quiet")

    def test_freeze_fixture_and_slow_motion(self):
        from freeze_replay import display_cases
        original,strict = display_cases()
        self.assertEqual(sum(bool(f["tags"]) for f in original["frames"]),16)
        self.assertEqual([i for i,f in enumerate(strict["frames"]) if f["tags"]],
                         [2,3,4,5,6,7,8,16,17])
        slow = display_cases(speed=1)[1]
        self.assertEqual([i for i,f in enumerate(slow["frames"]) if f["tags"]],
                         [2,3,4,5,6,7,8,16,17])

    def test_thin_motion_without_clock(self):
        guard = Continuity(near_freeze=True)
        image = Image.new("RGB",(640,360),"grey")
        guard.observe(image)
        image.paste("white",(101,120,102,200))
        self.assertIsNone(guard.observe(image))
        self.assertEqual(guard.observe(image),"repeat")
