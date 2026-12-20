from unittest import TestCase
from prospective_review import calls,panel,score,digest,RULES


def row(n,split="validation"):
    return dict(id=str(n),session=str(n),related_group=str(n),day=str(n),split=split,label="Rowan")


class PairedReview(TestCase):
    def test_reconstruct_only_complete_failures(self):
        queries=[row(1),row(2),dict(row(3),label="Not a goat")]
        names=["Rowan","Nova","Abstain"]
        metrics=score(queries,names)
        self.assertEqual(calls(queries,metrics),names)
        with self.assertRaises(ValueError):
            calls(queries,metrics,names[::-1])
        with self.assertRaises(ValueError):
            calls([row(1,"holdout")],metrics)
        queries=[row(i) for i in range(21)]
        names=["Nova"]*21
        metrics=score(queries,names)
        with self.assertRaises(ValueError):
            calls(queries,metrics)
        self.assertEqual(calls(queries,metrics,names),names)

    def test_changes_even_when_counts_tie(self):
        queries=[row(1),row(2)]
        gallery=[row(3,"train")]
        extra=[row(4,"train")]
        trial=dict(queries=digest(queries),provisional=extra,results={})
        for key,training,names in (("base",gallery,["Rowan","Nova"]),
                                   ("assisted",gallery+extra,["Nova","Rowan"])):
            trial["results"][key]=dict(selection=digest(training),count=len(training),
                                       scores={k:score(queries,names) for k in RULES})
        rows=panel(gallery,queries,trial)
        self.assertEqual(rows[0]["ridge"],dict(base="Rowan",assisted="Nova"))
        self.assertEqual(set(rows[0]),{"id","actual",*RULES})
        with self.assertRaises(ValueError):
            panel(gallery,queries[::-1],trial)
        extra[0]["session"]="1"
        with self.assertRaisesRegex(ValueError,"Related"):
            panel(gallery,queries,trial)
