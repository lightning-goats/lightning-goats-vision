from unittest import TestCase
from masked_followup import select


class Followup(TestCase):
    def setUp(self):
        self.row=dict(id="1",split="train",session="a",related_group="a",label="Nova",
                      day="2026-12-15",revision=1,reviewed_utc="2026-12-21T11:00:00+00:00")
        self.old=dict(timestamp="2026-12-20T14:00:00+00:00",provisional=[dict(self.row,batch="abc")])
        self.vote=dict(name="Nova",crop_id="1",batch="abc",day=self.row["day"],first="Nova",hint=0,
                       updated="2026-12-20T13:00:00+00:00",review_time=self.row["reviewed_utc"],expired=0)

    def check(self,**change):
        current=dict(samples=[self.row,dict(self.row,id="2",day="2026-12-21")])
        return select(self.old,current,[self.vote|change],"2026-12-21")

    def test_reject_prior_review_and_changed_votes(self):
        self.assertEqual(self.check()[0],[self.row])
        for bad in (dict(updated=self.row["reviewed_utc"]),dict(hint=1),dict(expired=1),
                    dict(first="Cosmo"),dict(name="Cosmo"),dict(batch="new")):
            with self.assertRaises(ValueError):
                self.check(**bad)

    def test_withheld_and_disagreement_remain_reviewed_examples(self):
        self.row["label"]="Dexter"
        self.assertEqual(self.check(first="Dexter")[0][0]["label"],"Dexter")
        self.row["split"]="holdout"
        with self.assertRaises(ValueError):
            self.check(first="Dexter")

    def test_panel_checks_current_roles_and_all_three_fits(self):
        from masked_panel import panel
        from assisted_trial import score
        q=[self.row]
        def result(name):
            calls={k:[name] for k in ("agreement","daily","ridge")}
            return dict(calls=calls,scores={k:score(q,v) for k,v in calls.items()})
        data=dict(scope="training",queries=q,day=self.row["day"],reviews=[],
                  results={arm:result("Nova") for arm in ("base","assisted","reviewed")})
        self.assertEqual(panel(data,dict(samples=q))[0]["actual"],"Nova")
        with self.assertRaises(ValueError):
            panel(data,dict(samples=[self.row|dict(split="holdout")]))
        data["results"]["reviewed"]=result("Cosmo")
        with self.assertRaises(ValueError):
            panel(data,dict(samples=q))
