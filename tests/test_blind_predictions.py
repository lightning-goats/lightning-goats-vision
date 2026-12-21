from unittest import TestCase
from blind_predictions import independent
from crop_similarity import Signature


class BlindTest(TestCase):
    def test_reject_related_dates_and_repeated_pixels(self):
        g=dict(id="g",session="s",related_group="r",split="train",day="2026-12-15")
        q=dict(id="q",session="t",related_group="u",split="train",day="2026-12-21")
        sig=Signature(0,bytes(768),1.)
        other=Signature(0,bytes([255])*768,1.)
        data={"g":sig,"q":other,"p":other}
        self.assertEqual(independent([g],[q],data),0)
        self.assertEqual(independent([g],[q,q|dict(id="p")],data),1)
        for key in ("day","related_group","session","id"):
            with self.assertRaises(ValueError):
                independent([g],[q|{key:g[key]}],data)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            independent([g],[q],data|dict(q=sig))
