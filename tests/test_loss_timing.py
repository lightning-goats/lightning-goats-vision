import unittest
from loss_timing import RecentOverlap,simulate


def item(n,x):
    box=[x,20,x+40,60]
    return dict(id=n,label=n,meta=dict(session="a",captured_utc="t",frame_size=[200,100],
                crop_box=box,box=box),session="a",captured_utc="t",calls={"ridge":"Nova"},split="train")


class LossTests(unittest.TestCase):
    def test_edge_veto_preserves_conflict_and_costs_correct_calls(self):
        rows=[item("Nova",100),item("Cosmo",2)]
        a=simulate(rows,0,"ridge")["metrics"]
        self.assertEqual([v["tick"] for v in a["baseline"]["transfers"]],list(range(2,8)))
        self.assertFalse(a["edge"]["transfers"])
        self.assertEqual(a["edge"]["counts"]["return_correct"],0)
        rows[0]=item("Nova",2)
        rows[1]=item("Cosmo",100)
        self.assertEqual(simulate(rows,1,"ridge")["metrics"]["edge"]["counts"]["correct"],0)

    def test_history_does_not_refresh_itself(self):
        h=RecentOverlap()
        box=(0,0,50,50)
        h.update([box,(10,10,60,60)])
        for _ in range(5):
            self.assertEqual(h.update([box]),{0})
        self.assertFalse(h.update([box]))

    def test_no_reserved_or_mixed_inputs(self):
        for bad in (dict(split="holdout"),dict(session="other")):
            with self.assertRaises(ValueError):
                simulate([item("Nova",60),item("Cosmo",10)|bad],0,"ridge")

    def test_dashboard_ticks_cannot_add_a_transfer(self):
        from loss_review import details
        rows=[item("Nova",100),item("Cosmo",2)]
        t=simulate(rows,0,"ridge")
        case=details([t],rows)[0]
        self.assertEqual(case["timeline"]["baseline"],list(range(2,8)))
        self.assertEqual(case["timeline"]["both"],[])
        t["metrics"]["both"]["transfers"].append(dict(tick=0,id="Cosmo",actual="Cosmo"))
        with self.assertRaises(ValueError):
            details([t],rows)

    def test_fresh_votes_only_after_overlap_history_clears(self):
        rows=[item("Nova",60),item("Cosmo",85)]
        metrics=simulate(rows,0,"ridge")["metrics"]
        self.assertEqual([v["tick"] for v in metrics["both"]["transfers"]],[5,6,7])
        self.assertEqual([v["tick"] for v in metrics["fresh"]["transfers"]],[7])

    def test_persistent_transfer_outlasts_hold(self):
        from prolonged_loss import extend
        rows=[item("Nova",60),item("Cosmo",85)]
        original=simulate(rows,0,"ridge")
        long=extend(rows,0,"ridge",original)
        self.assertEqual(long["metrics"]["fresh"]["counts"]["transfers"],18)
        self.assertEqual(original,simulate(rows,0,"ridge"))
