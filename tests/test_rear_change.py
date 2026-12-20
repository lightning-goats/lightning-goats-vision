import unittest

from rear_change import candidates, local, select
from rear_probe import compare


class RearChangeTest(unittest.TestCase):
    def test_separate_days_and_local_midnight(self):
        self.assertEqual(local("2026-12-17T06:52:00Z"),("2026-12-16",1432))
        pool = {(d,i):(d,i,None) for d in "abcd" for i in range(6)}
        keys = select(pool,"b",3)
        self.assertEqual(set(keys),{(d,i) for d in "acd" for i in (2,3,4)})
        with self.assertRaises(ValueError):
            select({k:v for k,v in pool.items() if k[0]!="d"},"b",3)

    def test_isolated_change_and_existing_match(self):
        import numpy as np
        bg = np.full((52,136),170,dtype=np.int16)
        q = bg.copy()
        q[10:20,20:35] = 50
        q[22,12] = 30
        self.assertEqual(candidates(bg,[bg]*9),[])
        self.assertEqual(candidates(q,[q]*9),[])
        proposed = candidates(q,[bg]*9)
        self.assertEqual(len(proposed),1)
        self.assertEqual(proposed[0]["box"],[460,180,528,228])
        targets = [[464,184,524,224]]
        self.assertEqual(compare(targets,[],proposed,0)["added"],[0])
        self.assertEqual(compare(targets,proposed,proposed,0)["extra"],[])
        with self.assertRaises(ValueError):
            candidates(q,[bg]*8)

    def test_background_variance_and_extreme_changes(self):
        import numpy as np
        bg = np.full((52,136),130,dtype=np.int16)
        q = bg.copy()
        q[10:20,20:35] = 75
        self.assertEqual(candidates(q,[bg-40]*4+[bg]+[bg+40]*4),[])
        self.assertEqual(candidates(bg-90,[bg]*9),[])

    def test_exclude_fragments_and_merges(self):
        from rear_filter import filter_rows
        base=[dict(box=[100,100,200,200],score=.8)]
        targets=[base[0]["box"],[195,100,295,200]]
        extra=[dict(box=b,score=.6) for b in ([110,120,150,160],[90,90,350,240],targets[1])]
        variants=filter_rows(targets,base,extra)
        self.assertEqual(variants["original"]["extra_unmatched"],2)
        self.assertEqual(variants["containment"]["extra"],extra[2:])
        self.assertEqual(variants["containment"]["added"],[1])
        self.assertEqual(variants["disjoint"]["extra"],[])
