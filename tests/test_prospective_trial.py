from unittest import TestCase
from unittest.mock import patch

import test_masked_review as fixtures
from masked_review import submit
from prospective_trial import pending,screen
from recognition_demo import png


class TrialTests(TestCase):
    def test_hidden_choices_remain_outside_export(self):
        case=fixtures.MaskedReview()
        case.setUp()
        self.addCleanup(case.doCleanups)
        key=case.add(1)
        case.add(2)
        before=case.crops.export()
        day=fixtures.DAY
        submit(case.store,day,case.current()["version"],["Newton",None])
        rows=pending(case.store,{day:"train"})
        self.assertEqual([(r["id"],r["label"]) for r in rows],[(key,"Newton")])
        self.assertEqual(case.crops.export(),before)
        with self.assertRaises(ValueError):
            pending(case.store,{day:"holdout"})
        case.crops.edit(key,"Defer",0,fixtures.STAMP)
        self.assertEqual(pending(case.store,{day:"train"}),[])

    def test_prevent_related_or_similar_validation(self):
        keys=("id","session","day","related_group")
        query=dict.fromkeys(keys,"query")|dict(split="validation")
        row=dict.fromkeys(keys,"extra")|dict(split="train")
        for key in keys:
            with self.assertRaisesRegex(ValueError,"overlap"):
                screen(None,[],[query],[row|{key:"query"}],lambda:None)
        raw=png((100,120,140))
        with patch("prospective_trial.read_crops",return_value=[(query,raw),(row,raw)]):
            with self.assertRaisesRegex(ValueError,"Repeated"):
                screen(None,[],[query],[row],lambda:None)
