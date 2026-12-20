import unittest

from arrival_absence import choose, evaluate


class AbsenceTest(unittest.TestCase):
    def setUp(self):
        self.vectors = {k:(v,)*27 for k,v in zip("abcd",[.1,.11,.12,.38])}
        self.rows = [dict(id=k,label=n) for k,n in zip("abcd",["Nova","Nova","Cosmo","Rowan"])]

    def test_removal_opens_margin(self):
        case = dict(prior="a",target="b",choices=list("bcd"),winner="b")
        report = evaluate([case],self.rows,self.vectors,lambda:None)
        self.assertEqual(report["failures"],[["a","b","c"]])
        self.assertEqual(report["counts"]["margin"]["held"],1)
        self.assertEqual(report["counts"]["margin"]["multi_false"],1)

    def test_single_candidate(self):
        result = choose("a",["c"],self.vectors)
        self.assertIn("margin",result)
        self.assertNotIn("margin_multi",result)
        self.assertEqual(choose("a",["d"],self.vectors),{"nearest":"d"})

    def test_no_answer_or_tie(self):
        self.vectors["b"] = self.vectors["c"]
        self.assertEqual(choose("a",["b","c"],self.vectors),{})
        with self.assertRaises(ValueError):
            choose("a",[],self.vectors)
