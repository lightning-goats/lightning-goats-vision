from importlib.util import find_spec
from io import BytesIO
from unittest import TestCase, skipUnless

from border_probe import changes, patches, replace


class BorderProbeTests(TestCase):
    def test_abstention_and_switches(self):
        rows = [dict(id=i,label="Rowan") for i in range(5)]
        def calls(names):
            return [dict(id=i,shown=n,days=1 if i==2 else 2) for i,n in enumerate(names) if n]
        a = calls(["Rowan","Nova",None,"Nova","Rowan"])
        b = calls([None,"Cosmo","Nova","Nova",None])
        outcome = changes(rows,{0,1,2,3},a,b,1)
        self.assertEqual(outcome["counts"],dict(samples=4,correct=1,wrong=2,new_correct=0,new_wrong=3,
                         kept=0,lost=1,avoided=1,persistent_wrong=1,introduced=2,switched=1))
        self.assertEqual(changes(rows,{0,1,2,3},a,b,2)["counts"]["introduced"],1)

    @skipUnless(find_spec("numpy") and find_spec("PIL"),"Image dependencies needed")
    def test_background_donors_and_equal_area_regions(self):
        import numpy as np
        from PIL import Image
        image = Image.new("RGB",(96,96),"white")
        image.paste("black",(22,22,74,74))
        data = BytesIO()
        image.save(data,"PNG")
        meta = dict(context_box=[0,0,192,192],crop_box=[48,48,144,144])
        tiles = patches(data.getvalue(),meta)
        self.assertTrue(all((v==255).all() for v in tiles))
        rgb = np.zeros((48,48,3))
        a,b = [replace(rgb,tiles,center=center) for center in (False,True)]
        for result in a,b:
            self.assertEqual(np.count_nonzero(result),256*3)
        self.assertFalse(rgb.any())
        self.assertFalse(a[8:40,8:40].any())
        self.assertFalse((a*b).any())
        meta["crop_box"][0] = 2
        self.assertIsNone(patches(data.getvalue(),meta))
        self.assertIsNone(patches(None,meta))
        meta["crop_box"][0] = -1
        with self.assertRaises(ValueError):
            patches(data.getvalue(),meta)
