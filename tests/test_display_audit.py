import unittest

from display_audit import assign,evaluate,fixture

LEFT = [0,0,.3,.3]
RIGHT = [.6,.6,.9,.9]


def tag(name="Nova",box=LEFT):
    return dict(name=name,box=box)


def animal(name="Nova",box=LEFT,identifiable=True):
    return tag(name,box) | dict(identifiable=identifiable)


def clip(frames,key="a",day="2026-12-10"):
    return dict(encounter=key,day=day,session=key,frames=[
        dict(ms=i*200,crossing=i in (1,2),animals=a,tags=t) for i,(a,t) in enumerate(frames)])


def score(*clips):
    return evaluate(dict(step_ms=200,scope="synthetic",encounters=clips))


class DisplayTest(unittest.TestCase):
    def test_wrong_and_spurious_tags_compete_by_geometry_only(self):
        animals = [animal(),animal("Cosmo",RIGHT)]
        tags = [tag("Nova",RIGHT),tag("Cosmo")]
        self.assertEqual(assign(animals,tags),(1,0))
        r = score(clip([(animals,tags),([],[tag()])]))
        self.assertEqual(r["overall"]["correct"],0)
        self.assertEqual(r["overall"]["named"],3)
        self.assertEqual(r["overall"]["unmatched_tags"],1)
        self.assertEqual(r["goats"]["Nova"]["precision"],0)
        self.assertEqual(len(r["errors"]),3)
        self.assertEqual(r["errors"][-1]["expected"],"spurious")
        self.assertEqual(r["crossings"][0]["wrong_frames"],1)

    def test_recovery_switch_duration_and_duplicate_accounting(self):
        r = score(clip([([animal()],tags) for tags in
                        ([tag()],[tag("Cosmo")],[tag("Cosmo")],[],[tag(),tag(box=RIGHT)])]))
        n = r["goats"]["Nova"]
        self.assertEqual((n["correct"],n["named"],n["visible"],n["unnamed"]),(2,3,5,1))
        self.assertAlmostEqual(n["precision"],2/3)
        self.assertEqual(n["switches_per_goat_hour"],7200)
        self.assertEqual(r["longest_error_ms"],400)
        self.assertEqual(r["recoveries"][0]["delay_ms"],600)
        self.assertEqual(r["duplicate_frames"][0]["ms"],800)
        self.assertEqual(r["crossings"][0]["duration_ms"],400)

    def test_absent_denominators_and_whole_day_sensitivity(self):
        a = clip([([animal()],[]),([animal(identifiable=False)],[tag()])])
        r = score(a)
        self.assertIsNone(r["goats"]["Rowan"]["precision"])
        self.assertIsNone(r["overall"]["coverage_omit_day_range"])
        self.assertEqual(r["overall"]["coverage"],0)
        self.assertEqual(r["overall"]["all_visible_coverage"],.5)
        b = clip([([animal(),animal(None,RIGHT,False)],[tag(),tag("Cosmo",RIGHT)])],"b","2026-12-11")
        r = score(a,b)
        self.assertEqual(r["unknown_visible"],1)
        self.assertEqual(r["overall"]["coverage_omit_day_range"],[0,1])
        self.assertEqual(r["overall"]["precision_omit_day_range"],[.5,1])
        self.assertEqual(r["overall"]["encounters"],2)
        self.assertEqual(r["errors"][0]["expected"],"unknown")
        empty = score(clip([([animal()],[])]))["overall"]
        self.assertEqual(empty["coverage"],0)
        self.assertEqual(empty["withheld"]["unspecified"],1)
        self.assertIsNone(empty["precision"])

    def test_fail_closed_on_unusable_annotations(self):
        a = clip([([animal()],[tag()])])
        with self.assertRaises(ValueError):
            score(a,a)
        a["frames"][0]["ms"] = 20
        with self.assertRaises(ValueError):
            score(a)
        for animals,tags in [([animal()],[tag(),tag("Cosmo")]),
                             ([animal(None)],[]),([animal(),animal(box=RIGHT)],[]),
                             ([],[tag(box=[0,0,1,2])]),([],[tag("Unknown")])]:
            with self.assertRaises(ValueError):
                score(clip([(animals,tags)]))

    def test_synthetic_tracking_cycle_counts_unassigned_goats(self):
        r = evaluate(fixture())
        self.assertEqual((r["frames"],r["overall"]["visible"],r["overall"]["named"]),(100,258,156))
        self.assertEqual(r["overall"]["precision"],1)
        self.assertLess(r["overall"]["coverage"],.70)
        self.assertEqual(r["overall"]["withheld"],dict(association=52,acquisition=26,
                         reconfirmation=24,layout=0,unspecified=0))
        for goat in r["goats"].values():
            self.assertEqual(sum(goat["withheld"].values()),goat["unnamed"])
        self.assertEqual(len(r["crossings"]),3)
        self.assertFalse(r["duplicate_frames"])
        self.assertFalse(r["errors"])
