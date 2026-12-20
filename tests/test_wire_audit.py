from io import BytesIO
from unittest import TestCase
from PIL import Image
from wire_audit import response, stats


def fixture(lines,size=96):
    image=Image.new("L",(size,size),70)
    for x in lines:
        image.paste(150,(x,0,x+1,size))
    out=BytesIO()
    image.save(out,"PNG")
    return out.getvalue()


class WireTest(TestCase):
    def test_multiple_aligned_bars(self):
        self.assertIsNone(response(fixture([],30)))
        self.assertEqual(response(fixture([])),0)
        self.assertEqual(response(fixture([15,25,35])),0)
        self.assertEqual(response(fixture([15,25,35,45])),40)

    def test_counts_both_costs(self):
        rows = [dict(label=n) for n in ("Dexter","Rowan","Unknown","Nova")]
        preds = [dict(ridge=["Dexter"],daily=None) for _ in rows]
        results = {m:dict(predictions=preds) for m in ("none","goat","goat-day")}
        scores = stats(rows,results,[True,True,False,True])
        self.assertEqual(scores[0],dict(mode="none",method="ridge",correct=0,wrong=1,lost=1,avoided=2))
        self.assertEqual(scores[1]["lost"],0)
