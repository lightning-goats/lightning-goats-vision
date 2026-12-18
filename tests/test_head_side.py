from importlib.util import find_spec
from unittest import TestCase, skipUnless

from head_side import predict
from recognition import NAMES


@skipUnless(find_spec("numpy"),"Requires numpy")
class SideTest(TestCase):
    def test_same_day_cannot_vote(self):
        import numpy as np
        refs = [dict(day=str(i),session=f"{i}-{name}",split="train",label=name)
                for i in range(4) for name in NAMES]
        query = [refs[0]]
        scores = np.zeros((1,len(refs)))
        scores[0,0] = 1
        scores[0,1::len(NAMES)] = .9
        first,accepted = predict(query,refs,scores)
        self.assertEqual((first[0],accepted[0]),(NAMES[1],NAMES[1]))
        scores[0,1+len(NAMES)] = 0
        self.assertEqual(predict(query,refs,scores)[1][0],"Abstain")
        with self.assertRaises(ValueError):
            predict(query,refs[:5],scores[:,:5])
        refs[-1]["split"]="validation"
        with self.assertRaises(ValueError):
            predict(query,refs,scores)

    @skipUnless(find_spec("PIL"),"Requires Pillow")
    def test_reference_halves_exclude_query_predictions(self):
        from hashlib import sha256
        from io import BytesIO
        from unittest.mock import Mock
        from PIL import Image
        from head_pair import PAIR
        from head_side import compare
        from recognition import digest

        images,rows,heads,rears,outputs = {},[],{},{},[]
        for day in ("a","b"):
            for i,name in enumerate(NAMES):
                buf = BytesIO()
                img = Image.new("RGB",(64,40),(i*48,ord(day),10))
                img.paste((20,20,20),(32,0,64,40))
                img.save(buf,format="PNG")
                key = sha256(buf.getvalue()).hexdigest()
                images[key] = buf.getvalue()
                rows.append(dict(id=key,split="train",day=day,label=name,session=key))
                heads[key],rears[key] = [0,0,20,20],[42,0,62,20]
                outputs.append(dict(id=key,method="baseline",day=day,box=heads[key]))
        locator = dict(predictions=outputs,version="v",selection=digest(heads),
                       rump_selection=digest(rears),config=PAIR)
        def run():
            return compare(rows,heads,images.get,Mock(),rumps=rears,locator=locator,version="v")
        self.assertEqual(run()["summary"]["half"]["first"]["correct"],10)
        for p in outputs:
            if p["day"]=="a":
                p["box"]=rears[p["id"]]
        # All five queries on b must still match despite changed predictions on a.
        self.assertGreaterEqual(run()["summary"]["half"]["first"]["correct"],5)
        outputs[0].pop("day")
        with self.assertRaisesRegex(ValueError,"recording day"):
            run()
        from head_pair import compare as locate
        locator = locate(rows,heads,images.get,Mock(),rumps=rears)
        locator["version"]="v"
        self.assertEqual(run()["summary"]["whole"]["first"]["correct"],10)
        locator["version"]="stale"
        with self.assertRaises(ValueError):
            run()
