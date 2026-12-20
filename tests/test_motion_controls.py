from unittest import TestCase
from PIL import Image
from motion_controls import measure,summary


class Controls(TestCase):
    def test_small_shifts_and_uniform_regions(self):
        im=Image.new("RGB",(144,120),"gray")
        self.assertTrue(all(v["held"] for v in measure(im).values()))
        im.paste("black",(45,20,85,90))
        result=measure(im)
        self.assertTrue(result["0"]["held"])
        self.assertFalse(result["4"]["held"])
        with self.assertRaises(ValueError):
            measure(Image.new("RGB",(8,8)))

    def test_accounting(self):
        def row(name,correct):
            return dict(label=name,correct=correct,cases={"1":dict(held=True)})
        result=summary([row("Cosmo",False),row("Newton",True)])
        self.assertEqual(result["all"]["held"]["1"],2)
        self.assertEqual(result["correct"]["total"],1)
        self.assertEqual(result["Rowan"]["total"],0)
        with self.assertRaises(ValueError):
            summary([row("Unknown",False)])
