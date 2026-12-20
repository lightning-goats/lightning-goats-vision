import unittest
from lighting_matches import compare,summarize


class LightingTests(unittest.TestCase):
    def setUp(self):
        self.query=dict(id=0,day=0,label="Rowan",split="train")
        self.rows=[dict(id=i+1,day=d,label=n,split="train") for i,(n,d) in enumerate([
            ("Nova",1),("Rowan",1),("Nova",1),("Nova",2),("Cosmo",2),("Newton",1),("Dexter",1)])]
        self.tags=dict(enumerate("SSOOOOOO"))
        self.scores=[.92,.91,.90,.89,.88,.87,.86]
        self.prior=dict(own=dict(id=2,similarity=.91),rival=dict(id=1,similarity=.92),pred=dict(ridge=None))

    def case(self):
        return compare(self.rows,self.scores,self.query,self.tags,self.prior)

    def test_same_goat_and_day_control(self):
        c=self.case()
        self.assertEqual(c["rival"]["pool"],2)
        self.assertEqual(c["rival"]["same"],1)
        stats=summarize([c])["S"]
        self.assertEqual(stats["rival_expected"],.5)
        self.assertEqual(stats["rival_observed"],1)
        self.assertEqual(stats["recovered"],1)
        self.assertEqual(stats["own_mixed"],0)
        self.assertEqual(stats["wrong"],0)

    def test_all_competitors_required(self):
        self.tags[7]="S"
        self.assertFalse(self.case()["complete"])
        self.assertEqual(summarize([self.case()])["S"]["eligible"],0)

    def test_frozen_queries_and_matches(self):
        self.scores[0]=.3
        with self.assertRaises(ValueError):
            self.case()
        self.scores[0]=.92
        self.query["split"]="validation"
        with self.assertRaises(ValueError):
            self.case()

    def test_review_requires_exclusion_and_disjoint_date(self):
        from lighting_review import validate
        from recognition import digest
        rows=[dict(r,session=r["id"],related_group=r["id"]) for r in [self.query,*self.rows[:4]]]
        notes=dict(selection=digest(rows),lighting={i:self.tags[i] for i in range(5)})
        cases=[]
        for r in rows:
            train=[s for s in rows if s["day"]!=r["day"]]
            def first(same):
                return next((s for s in train if (s["label"]==r["label"])==same),None)
            if first(True) is None:
                continue
            prior=dict(own=dict(id=first(True)["id"],similarity=.5),
                       rival=dict(id=first(False)["id"],similarity=.5),pred=dict(ridge=None))
            cases.append(compare(train,[.5]*len(train),r,self.tags,prior))
        with self.assertRaises(ValueError):
            validate(rows,notes,cases[:-1])
        validate(rows,notes,cases)
        cases[0]["own"]=cases[0]["own"]|dict(id=0,day=0,tag="S")
        with self.assertRaises(ValueError):
            validate(rows,notes,cases)
