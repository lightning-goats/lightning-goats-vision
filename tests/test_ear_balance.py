from itertools import combinations
from unittest import TestCase

from ear_balance import expected_max, balance, paired
from recognition import NAMES, digest


class BalanceTest(TestCase):
    def test_matches_enumeration_including_ties(self):
        values = [.2,.7,-.1,.7,.9]
        for k in range(1,len(values)+1):
            maxima = [max(x) for x in combinations(values,k)]
            self.assertAlmostEqual(expected_max(values,k),sum(maxima)/len(maxima))
        for k in (0,6):
            with self.assertRaises(ValueError):
                expected_max(values,k)
        with self.assertRaises(ValueError):
            expected_max([float("nan")],1)

    def test_equal_support(self):
        refs = [(.8 if name=="Dexter" else .2,dict(split="train",label=name)) for name in NAMES]
        refs.append((.91,dict(split="train",label="Rowan")))
        self.assertEqual(balance(refs)["name"],"Dexter")
        self.assertEqual(balance(refs)["k"],1)
        with self.assertRaises(ValueError):
            balance([r for r in refs if r[1]["label"]!="Dexter"])
        refs[-1][1]["split"]="holdout"
        with self.assertRaises(ValueError):
            balance(refs)

    def test_pairing(self):
        def batch(i,ids):
            report = dict(batch=i,revision="a",selection=digest([0,1,2]),source="b",
                          positions="c",margin=.02,support={"Dexter":3},
                          results=[dict(id=k,actual="Dexter",original=dict(name="Rowan",margin=.03),
                                        balanced=dict(name="Dexter",margin=.02 if k==1 else .04)) for k in ids])
            return report|dict(checksum=digest(report))
        first = batch(0,[0,2])
        second = batch(1,[1])
        stats = paired([first,second])
        self.assertEqual(stats["original"]["wrong"],3)
        self.assertEqual(stats["balanced"]["correct"],2)
        self.assertEqual(stats["balanced"]["confusion"]["Dexter"]["unnamed"],1)
        for reports in ([first],[first,batch(1,[0])],[first,batch(1,[4])],[second,first],
                        [first,second|dict(source="c")]):
            with self.assertRaises(ValueError):
                paired(reports)

    def test_examples_hide_ties_and_reject_same_session(self):
        from balance_review import examples
        rows = [dict(id=i,label=n,split="train",session=i,day=i,related_group=i)
                for i,n in enumerate(("Dexter","Rowan"))]
        result = dict(id=0,actual="Dexter",original=dict(name="Rowan",margin=.04,reference=1),
                      balanced=dict(name="Dexter",margin=.02,k=3))
        batches = [dict(margin=.02,results=[result])]
        self.assertIsNone(examples(batches,rows)[0]["balanced"])
        rows[1]["session"]=0
        with self.assertRaises(ValueError):
            examples(batches,rows)
