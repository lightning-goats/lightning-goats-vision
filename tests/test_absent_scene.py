import unittest
from absent_scene import evaluate


def row(name,claim,x=0,width=30):
    box=[x,0,x+width,30]
    return dict(split="train",session="a",captured_utc="t",label=name,id=name,calls={"ridge":claim},
                meta=dict(box=box,crop_box=box,frame_size=[200,100],session="a",captured_utc="t"))


class AbsenceTests(unittest.TestCase):
    def test_hidden_conflict_and_removal(self):
        group=[row("Nova","Nova"),row("Rowan","Nova",100,5)]
        normal=evaluate([group],{},"ridge")
        strict=evaluate([group],{},"ridge",True)
        self.assertEqual(normal["stats"]["correct"],1)
        self.assertEqual(strict["stats"]["correct"],0)
        self.assertFalse(strict["failures"])
        group[1]=row("Rowan","Nova",100)
        result=evaluate([group],{},"ridge")
        self.assertEqual(result["stats"]["new_wrong"],1)
        self.assertEqual(result["failures"][0]["selected"],"Rowan")
        self.assertFalse(result["natural"])

    def test_only_full_scenes_establish_absence(self):
        group=[row("Newton","Nova"),row("Cosmo",None,100)]
        scene=dict(keys=["Cosmo","Newton"],assisted=True)
        result=evaluate([group],{"a":scene},"ridge")
        self.assertEqual(result["by_name"]["Nova"]["claimed"],1)
        self.assertFalse(evaluate([group[:1]],{"a":scene},"ridge")["natural"])
        group[0]["split"]="validation"
        with self.assertRaises(ValueError):
            evaluate([group],{},"ridge")

    def test_pair_must_share_receipt(self):
        from absent_review import panel
        rows=[row("Newton","Nova"),row("Nova","Nova",100)]
        r=evaluate([rows],{},"ridge")
        self.assertEqual(len(panel(rows,{},r)["failures"]),1)
        rows[0]["session"]="other"
        with self.assertRaises(ValueError):
            panel(rows,{},r)
