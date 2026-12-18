import unittest

from proposal_identity import filter_claims,measure


class ProposalTest(unittest.TestCase):
    def test_duplicate_cannot_add_coverage(self):
        rows = [dict(session="frame",id=k,canonical="a",label="Newton") for k in "ab"]
        result = measure(rows,["Newton","Newton"])
        self.assertEqual([result[k] for k in ("targets","correct","wrong","duplicate_claims")],[1,1,1,1])
        only = measure(rows,[None,"Newton"])
        self.assertEqual((only["correct"],only["wrong"]),(1,0))
        rows[1]["label"]="Nova"
        with self.assertRaises(ValueError):
            measure(rows,[None,None])

    def test_conflicts_overlap_and_spurious_claim(self):
        boxes = [(0,0,20,20),(30,0,50,20),(65,0,85,20)]
        self.assertEqual(filter_claims(boxes,["Nova","Nova","Rowan"]),[None,None,"Rowan"])
        self.assertEqual(filter_claims([boxes[0],(1,0,21,20)],["Nova","Rowan"]),[None,None])
        self.assertEqual(filter_claims(boxes*3,["Nova"]+[None]*8),[None]*9)
        rows = [dict(session="frame",id="a",canonical="a",label="Not a goat")]
        self.assertEqual(measure(rows,["Nova"])["wrong"],1)
