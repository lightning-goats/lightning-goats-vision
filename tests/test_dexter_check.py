from unittest import TestCase
from dexter_check import veto, compare


class DexterTest(TestCase):
    def test_only_dexter_can_be_withheld(self):
        actual=["Dexter","Rowan","Nova",None,"Dexter"]
        self.assertEqual(veto(actual,["Rowan","Dexter",None,"Dexter","Dexter"]),
                         [None,"Rowan","Nova",None,"Dexter"])
        with self.assertRaises(ValueError):
            veto(actual,[])

    def test_duplicate_and_wrong(self):
        rows=[dict(id=str(i),label=n,session="one",canonical=str(min(i,1)))
              for i,n in enumerate(("Rowan","Dexter","Dexter"))]
        result=compare(rows,["Dexter"]*3,[None,"Dexter",None])
        self.assertEqual(result["original"]["wrong"],2)
        self.assertEqual(result["filtered"]["wrong"],0)
        self.assertEqual(result["filtered"]["correct"],1)
