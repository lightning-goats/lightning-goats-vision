import unittest

from foreground_probe import source, assignments


class ForegroundTest(unittest.TestCase):
    def test_reflected_and_plain_boxes_agree_at_edges(self):
        for box in ((0,0,140,120),(910,400,960,576),(0,0,960,576)):
            x,y,u,v=box
            self.assertEqual(source(box,False),source((960-u,y,960-x,v),True))
        self.assertEqual(source((910,400,960,576),True),[160,544,210,720])
        with self.assertRaises(ValueError):
            source((0,0,961,576),True)

    def test_weak_box_adds_only_unmatched_target(self):
        boxes = [(0,0,40,40),(30,0,70,40)]
        candidates = [dict(box=boxes[0],score=.4),dict(box=boxes[0],score=.2),
                      dict(box=boxes[1],score=.25)]
        self.assertEqual(assignments(boxes,candidates),dict(strong=[0],added=[1]))

    def test_bounded_lift_preserves_saved_image_and_coordinates(self):
        from foreground_probe import tone_table, variants
        for mode in ("sqrt","shadow"):
            table=tone_table(mode)
            self.assertEqual(len(table),768)
            self.assertEqual(table[:256]*3,table)
            self.assertEqual(table[:256],sorted(table[:256]))
            self.assertEqual((table[0],table[255]),(0,255))
            self.assertGreater(table[30],30)
        with self.assertRaises(ValueError):
            tone_table("other")
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow required")
        image=Image.new("RGB",(15,20),(0,30,255))
        items=list(variants(image,True))
        self.assertEqual([k for k,_,_ in items],["lower","sqrt","shadow"])
        self.assertTrue(all(p.size==image.size and not flip for _,p,flip in items))
        self.assertEqual(image.getpixel((0,0)),(0,30,255))
        self.assertEqual(items[-1][1].getpixel((0,0)),(0,60,255))
        self.assertEqual([k for k,_,_ in variants(image,False)],["lower","reflected"])
