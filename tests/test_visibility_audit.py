from unittest import TestCase

from visibility_audit import flags, summarize


def item(box, session="a", stamp="t"):
    return dict(frame_size=[1000,500], box=box, crop_box=box, session=session, captured_utc=stamp)


class VisibilityTest(TestCase):
    def test_shared_area_depends_on_query_size(self):
        small = item([100,100,120,120])
        large = item([118,50,350,200])
        self.assertEqual(flags([small,large]), [{"covered"},set()])
        large["box"][0] += 1
        self.assertEqual(flags([small,large]), [set(),set()])

    def test_only_compare_matching_frame(self):
        box = [30,30,90,100]
        rows = [item(box),item(box,"b"),item(box,stamp="later")]
        self.assertEqual(flags(rows), [set(),set(),set()])
        self.assertEqual(flags([rows[0],rows[0]]), [{"tracker","covered"}]*2)

    def test_edges_and_annotations_are_separate(self):
        r = item([1,4,99,15])
        r["conditions"] = ["partial"]
        self.assertEqual(flags([r]), [{"edge","shape","tag_partial"}])
        r["crop_box"] = [20,4,99,15]
        with self.assertRaises(ValueError):
            flags([r])

    def test_account_for_abstentions_and_negatives(self):
        result = summarize(["Nova","Unknown","Cosmo","Nova"],
                           ["Nova","Nova","Abstain","Cosmo"],
                           [{"shape","covered"},{"shape"},{"covered"},{"tag_partial"}])
        combined = result["shape_covered"]
        self.assertEqual((combined["blocked"],combined["lost"],combined["avoided"]), (3,1,1))
        self.assertEqual(combined["lost_by_name"]["Nova"],1)
        self.assertEqual(combined["avoided_by_name"]["Nova"],1)
        self.assertEqual(result["annotation_only"]["avoided_by_name"]["Cosmo"],1)
