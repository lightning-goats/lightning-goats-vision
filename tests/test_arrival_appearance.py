from unittest import TestCase

from arrival_appearance import encounters, outcome


def row(session,name,day=15):
    return dict(session=session,label=name,split="train",day=day,
                captured_utc=f"2026-12-{day}T12:{session:02}:00+00:00")


class AppearanceTest(TestCase):
    def test_nearest_prior_no_cross_day(self):
        rows = [row(4,"Nova"),row(4,"Newton"),row(2,"Nova"),row(1,"Nova"),
                row(5,"Newton",16),row(5,"Dexter",16),row(4,"Unknown")]
        self.assertEqual(list(encounters(rows)),[(rows[2],rows[0],rows[1],120.)])
        rows.append(dict(row(7,"Nova"),split="validation"))
        with self.assertRaises(ValueError):
            list(encounters(rows))

    def test_duplicate_label(self):
        rows = [row(1,"Nova"),row(2,"Nova"),row(2,"Newton"),row(2,"Nova")]
        self.assertFalse(list(encounters(rows)))

    def test_orders_and_appearance(self):
        for reverse in (False,True):
            features = [(.1,),(.12,),(.3,)]
            self.assertEqual(outcome(features,"motion",reverse),"correct" if reverse else "wrong")
            self.assertEqual(outcome(features,"appearance",reverse),"correct")
            self.assertEqual(outcome([(.1,),(.9,),(.7,)],"appearance",reverse),"lost")
