from datetime import datetime, timedelta, UTC
from unittest import TestCase

from reference_groups import group_views, measure


class ReferenceTests(TestCase):
    def sample(self, i, minute, left=0, *, day=1, channel=13, name="Nova"):
        when = (datetime(2026,12,day,12,tzinfo=UTC)+timedelta(minutes=minute)).isoformat()
        return (dict(id=i,label=name,day=day,session=str(i),captured_utc=when,split="train"),
                dict(session=str(i),captured_utc=when,channel=channel,frame_size=[1280,720],
                     box=[left,0,left+100,50]))

    def test_temporal_chain_anchored_to_first_and_previous_boxes(self):
        items = [self.sample(0,0),self.sample(1,30,10),self.sample(2,40,20),
                 self.sample(3,71,20),self.sample(4,72,20,channel=12),
                 self.sample(5,73,20,name="Rowan"),self.sample(6,73,20,day=2)]
        rows,records = zip(*reversed(items))
        self.assertEqual(group_views(rows,records),{0:0,1:0,2:2,3:3,4:4,5:5,6:6})
        rows[0]["split"]="validation"
        with self.assertRaises(ValueError):
            group_views(rows,records)

    def test_wrong_claim_with_three_receipts_and_one_group(self):
        items = [self.sample(i,10*i) for i in range(3)] + [self.sample(3,1,day=2,name="Cosmo")]
        rows,records = zip(*items)
        calls = [dict(id=3,actual="Cosmo",shown="Nova",days=1,receipts=3)]
        groups = group_views(rows,records)
        result = measure(rows,groups,calls,{3:[2,1,0]})
        self.assertEqual(result["calls"][0]["groups"],1)
        self.assertEqual(result["totals"]["original"]["Nova"]["wrong"],1)
        self.assertEqual(result["totals"]["groups_2"]["Nova"]["wrong"],0)
        with self.assertRaises(ValueError):
            measure(rows,groups,calls,{3:[3,1,0]})
