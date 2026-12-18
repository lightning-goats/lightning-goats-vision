from unittest import TestCase
from unittest.mock import Mock

from coat_validation import decide, partition, score
from recognition import NAMES, digest
from reviewed_dataset import FEATURE_VERSION


class ValidationTest(TestCase):
    def setUp(self):
        self.gallery = [
            dict(label=name,day="2026-12-15",session=str(i),id=digest(i))
            for i,name in enumerate((*NAMES,"Nova","Nova","Unknown"))]
        self.scores = [.8,.95,.73,.74,.72,.91,.90,.78]

    def test_other_identities_and_negatives_veto_support(self):
        self.assertEqual(decide(self.gallery,self.scores,set())["name"],"Nova")
        for reason in ("shape","covered"):
            self.assertIsNone(decide(self.gallery,self.scores,{reason}))
        self.scores[-1] = .90
        self.assertIsNone(decide(self.gallery,self.scores,set()))
        self.scores[-1] = .78
        self.gallery[-2]["session"] = self.gallery[-3]["session"]
        self.assertIsNone(decide(self.gallery,self.scores,set()))

    def test_wrong_reference_two_day_veto_and_omission(self):
        query = dict(label="Cosmo",id=digest("q"),day="2026-12-17",session="query")
        def evaluate():
            return score(self.gallery,[query],[self.scores],[set()],Mock())
        results = evaluate()
        self.assertEqual(results[1]["failures"][0]["reference_id"],digest(1))
        self.assertEqual(results[2]["confusion"]["Cosmo"]["Abstain"],1)
        self.assertEqual(results[1]["omitted_identity"]["Cosmo"]["rejected"],0)
        self.gallery[-2]["day"]="2026-12-16"
        self.assertEqual(evaluate()[2]["confusion"]["Cosmo"]["Nova"],1)
        query["label"]="Nova"
        self.assertEqual(evaluate()[2]["omitted_identity"]["Nova"]["rejected"],1)

    def test_holdout_never_consumed(self):
        rows=[dict(s,split="train",related_group=s["id"]) for s in self.gallery]
        for i,role in enumerate(("validation","holdout")):
            rows.append(dict(label="Cosmo",id=digest(role),day=f"2026-12-2{i}",session=role,
                             related_group=role,split=role))
        manifest=dict(samples=rows,embedding_revision=FEATURE_VERSION,schema=1,synthetic=True)
        manifest["dataset_version"]=digest(manifest)
        audit=dict(dataset_version=manifest["dataset_version"],final=False,
                   counts={"cross_split":0},repeated_training={rows[5]["id"]:rows[1]["id"]})
        gallery,queries=partition(manifest,audit)
        self.assertEqual(queries,[rows[-2]])
        self.assertEqual(len(gallery),7)
        self.assertTrue(all(s["split"]=="train" for s in gallery))
        with self.assertRaises(ValueError):
            partition(manifest,audit|{"final":True})
