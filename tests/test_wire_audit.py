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
        self.assertLess(response(fixture([15,25,35])),8)
        self.assertEqual(response(fixture([15,25,35,45])),40)

    def test_counts_both_costs(self):
        rows = [dict(label=n) for n in ("Dexter","Rowan","Unknown","Nova")]
        preds = [dict(ridge=["Dexter"],daily=None) for _ in rows]
        results = {m:dict(predictions=preds) for m in ("none","goat","goat-day")}
        scores = stats(rows,results,[True,True,False,True])
        self.assertEqual(scores[0],dict(mode="none",method="ridge",correct=0,wrong=1,lost=1,avoided=2))
        self.assertEqual(scores[1]["lost"],0)

    def test_complete_selection(self):
        from wire_audit import combine
        from recognition import digest
        gallery=[dict(id=str(i)) for i in range(7)]
        def part(i,rows):
            data=dict(metadata="same",offset=i,values=rows)
            return data|dict(checksum=digest(data))
        a,b=[part(i,gallery[i::2]) for i in range(2)]
        self.assertEqual(combine(gallery,[a,b],"same"),gallery)
        for parts in ([a],[b,a],[a,part(1,gallery[1:3:2])],[a,b|dict(checksum="invalid")]):
            with self.assertRaises(ValueError):
                combine(gallery,parts,"same")
