from hashlib import sha256
from struct import pack
from unittest import TestCase
from unittest.mock import Mock
from crop_shape import extreme, inspect
from recognition import digest


def header(w,h):
    return b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"+pack(">II",w,h)


class ShapeTest(TestCase):
    def test_boundary(self):
        for w,h in ((30,10),(10,30)):
            self.assertFalse(extreme(header(w,h)))
            self.assertTrue(extreme(header(31,10) if w>h else header(10,31)))
        with self.assertRaises(ValueError):
            extreme(header(0,1))

    def test_reads_only_training_queries(self):
        raw=header(31,10)
        key=sha256(raw).hexdigest()
        rows=[dict(id=k,label="Nova",split=role,day=day,session=day,related_group=day)
              for k,role,day in [(key,"train","2026-12-15"),("a"*64,"holdout","2026-12-20")]]
        manifest=dict(samples=rows,synthetic=True,schema=1,embedding_revision="test")
        version=digest(manifest)
        manifest["dataset_version"]=version
        audit=dict(dataset_version=version,final=False,counts={"cross_split":0},repeated_training={})
        case=dict(evaluation_set=digest([(key,"Nova","2026-12-15")]),
                  per_goat={"Cosmo":dict(named=1,correct=0)},failures=[dict(shown="Cosmo",crop_id=key)])
        report=dict(version=version,scores={"combined":{"reviews":{"3":case}}})
        store=Mock()
        store.crops.image.return_value=raw
        result=inspect(store,manifest,audit,report)
        store.crops.image.assert_called_once_with(key)
        self.assertEqual(result["named_excluded"],1)
        self.assertEqual(result["avoided"]["3"],1)
        case["failures"]=[]
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            inspect(store,manifest,audit,report)
