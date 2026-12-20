from unittest import TestCase
from PIL import Image
from clip_rear import views,restore,evaluate


class ClipRear(TestCase):
    def test_geometry(self):
        im=Image.new("RGB",(960,540),"grey")
        im.paste("black",(460,100,510,140))
        images=views(im)
        self.assertEqual(images["contrast"].size,(260,200))
        self.assertEqual(images["gate"].getpixel((25,25)),(0,0,0))
        self.assertEqual(restore((20,20,70,60),"gate"),restore((460,100,510,140),"full"))
        for b in [(0,20,70,60),(10,0,70,60),(10,20,260,60),(10,20,70,200)]:
            self.assertIsNone(restore(b,"contrast"))
        with self.assertRaises(ValueError):
            views(images["gate"])

    def test_no_double_count_or_uncertain_credit(self):
        boxes=[[100,100,200,200],[300,100,410,200],[500,100,600,200]]
        targets=[dict(box=b,uncertain=i==2) for i,b in enumerate(boxes)]
        p=[dict(box=b,score=s) for b,s in zip(boxes,[.7,.3,.5])]
        result=evaluate(targets,dict(full=p[:2],gate=p,contrast=[]))
        self.assertEqual(result["inclusive"]["baseline"],[0])
        self.assertEqual(result["inclusive"]["comparisons"]["gate0.2"],dict(added=[1,2],extra=0))
        self.assertEqual(result["conservative"]["comparisons"]["gate0.4"],dict(added=[],extra=1))
        self.assertEqual(result["conservative"]["comparisons"]["gate0.2"],dict(added=[1],extra=1))
