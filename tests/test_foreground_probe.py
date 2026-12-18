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
