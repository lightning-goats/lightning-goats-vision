import json
from unittest import TestCase

from priority_replay import measure, order


class ReplayTest(TestCase):
    def setUp(self):
        self.rows, self.meta = [], {}
        for i,(left,top) in enumerate(((10,10),(10,10),(10,10),(10,100),(10,10))):
            day = "2026-12-"+("14" if i==0 else "16" if i==4 else "15")
            r = dict(id=str(i),split="train",session=str(i),day=day,label="Cosmo")
            self.rows.append(r)
            self.meta[r["id"]] = json.dumps(dict(origin="instar-snapshot",channel=13,
                source="approved-recording",frame_size=[300,180],box=[left,top,left+40,top+30],
                captured_utc=day+"T16:00:00Z",session=str(i),timestamp_basis="received",
                track="1",score=i/10))
        self.day = "2026-12-15"

    def test_order_only_sees_prior_days_and_unlabeled_queries(self):
        def run(mode):
            page = order(self.rows,self.meta,self.day,mode)
            self.assertTrue(all(r["label"] is None for r in page))
            return [r["id"] for r in page]
        self.assertEqual(run("original"),["1","2","3"])
        self.assertEqual(run("rare"),["3","1","2"])
        self.assertEqual(run("rotate"),["1","3","2"])
        self.assertEqual(run("overlap"),["1","3","2"])
        self.rows[1]["label"] = "Nova"
        self.assertEqual(run("rare"),["3","1","2"])
        self.rows[1]["split"] = "holdout"
        with self.assertRaises(ValueError):
            run("rare")

    def test_count_matches_to_prior_and_earlier_picks_only(self):
        page = order(self.rows,self.meta,self.day,"original")
        result = measure(page,self.rows,[(0,1,.9),(1,2,.9),(3,4,.9)],self.day,3)
        self.assertEqual(result["novel"],1)
        self.assertEqual(result["named"],1)
        self.assertEqual(result["receipts"],3)
        self.rows[3]["label"] = "Not a goat"
        self.assertEqual(measure(page,self.rows,[(0,1,.9),(1,2,.9)],self.day,3)["named"],0)

    def test_refresh_is_ephemeral_and_delays_overlap(self):
        from unittest.mock import Mock
        check = Mock()
        page = order(self.rows,self.meta,self.day,"overlap",refresh=True,check=check)
        self.assertEqual([r["id"] for r in page],["1","3","2"])
        self.assertEqual([r["label"] for r in page],[None]*3)
        check.assert_called_once()
        self.assertEqual(len(order(self.rows,self.meta,self.day,"original")),3)

    def test_rebuild_carries_forward_reviewed_receipts(self):
        self.rows[2]["session"] = "1"
        m = json.loads(self.meta["2"])
        m.update(session="1",box=[58,10,98,40])
        self.meta["2"] = json.dumps(m)
        page = order(self.rows,self.meta,self.day,"balanced",refresh=True)
        self.assertEqual([r["id"] for r in page],["1","3","2"])
