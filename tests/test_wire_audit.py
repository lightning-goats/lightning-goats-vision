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

    def test_reference_must_be_cross_day(self):
        from wire_cases import cases
        from recognition import digest
        query=dict(id="q",label="Rowan",day="a",split="train",session="1",related_group="1",captured_utc="a")
        ref=dict(query,id="r",label="Dexter",day="b",session="2",related_group="2")
        empty=dict(ridge=None)
        guess=dict(ridge=("Dexter","r",.3),daily=None)
        def compare(row):
            gallery=[query,row]
            trial=dict(omitted="Rowan",version="test",selection=digest(gallery),
                       results=dict(none=dict(predictions=[empty,empty]),goat=dict(predictions=[guess,empty])))
            wire=dict(version="test",selection=digest(gallery),values=[dict(id=k,wire=10) for k in ("q","r")],
                      comparisons=[dict(source=digest(trial))])
            return list(cases(gallery,wire,[trial]))
        self.assertEqual(compare(ref)[0]["reference"]["label"],"Dexter")
        for bad in (dict(day="a"),dict(split="holdout"),dict(label="Nova"),dict(related_group="1")):
            with self.assertRaises(ValueError):
                compare(ref|bad)
