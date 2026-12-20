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

    def test_archive_split_and_totals(self):
        from dexter_review import compare as panels
        gallery=[dict(id="a",canonical="a",session="s",label="Rowan",split="train")]
        queries=[dict(id="b",canonical="b",session="v",label="Dexter",split="validation")]
        base=dict(version="v",revision="r",gain=1.15)
        missing=base|dict(scores={"ridge":compare(gallery,["Dexter"],[None])})
        val=base|dict(scores={"guarded-ridge":compare(queries,["Dexter"],["Dexter"])})
        self.assertEqual(len(panels(gallery,queries,missing,val)),2)
        with self.assertRaises(ValueError):
            panels(gallery,[queries[0]|dict(split="holdout")],missing,val)
        val["scores"]["guarded-ridge"]["filtered"]["goats"]["Dexter"]["correct"]=0
        with self.assertRaises(ValueError):
            panels(gallery,queries,missing,val)
