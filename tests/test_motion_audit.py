import unittest
from motion_audit import compare


class MotionAuditTest(unittest.TestCase):
    def setUp(self):
        self.reference = {"source":"example", "boxes":[[10,10,60,60]]*18}
        self.report = {"source":"example", "hz":5, "status":"measured", "frames":[
            {"timestamp":(t+.5)/5, "items":[{"box":[10,10,60,60], "appearance":[.2]}]}
            for t in range(18)]}

    def test_browser_projection_uses_fresh_gated_detection_without_private_data(self):
        from browser_zones import motion_frames
        self.report["frames"][2]["items"][0]["box"] = [11,11,60,60]
        self.report["frames"][3]["items"] = []
        rows = motion_frames(self.report,self.reference)
        self.assertEqual(set(rows[2]),{"ms","track","target","box"})
        self.assertEqual(rows[2]["ms"],500)
        self.assertEqual(rows[2]["box"],[11/1920,11/1080,49/1920,49/1080])
        self.assertEqual(rows[2]["target"],[10/1920,10/1080,50/1920,50/1080])
        self.assertEqual([i for i,r in enumerate(rows[:7]) if r["box"]],[2,6])
        with self.assertRaises(ValueError):
            motion_frames(self.report,self.reference | {"source":"other"})

    def test_training_clip_bounds_and_projection(self):
        from browser_zones import motion_frames
        self.report["frame_size"]=[1280,720]
        self.assertEqual(motion_frames(self.report,self.reference)[2]["box"],
                         [10/1280,10/720,50/1280,50/720])
        self.report["frames"][2]["weak"]=[dict(box=[600,400,1400,610],score=.3)]
        with self.assertRaises(ValueError):
            compare(self.report,self.reference)
        self.report["frames"][2]["weak"]=[]
        self.reference["boxes"][2]=[0,0,500,800]
        with self.assertRaises(ValueError):
            compare(self.report,self.reference)

    def test_gap_and_epoch_distinction(self):
        result = compare(self.report, self.reference)
        self.assertEqual(result["observed"]["motion"]["matches"],18)
        self.assertEqual(result["one_hz"]["overlap"]["matches"],4)
        self.assertEqual(result["two_misses"]["overlap"]["changes"],1)
        self.assertEqual(result["two_misses"]["motion"]["changes"],0)
        self.assertEqual(result["three_misses"]["motion"]["changes"],1)
        reset = result["new_epoch"]["appearance"]
        self.assertEqual(reset["changes"],0)
        self.assertEqual(reset["events"],[dict(index=9,missing=0,reset=True,new_id=True)])

    def test_no_match_or_misaligned_input(self):
        for frame in self.report["frames"]:
            frame["items"] = []
        result = compare(self.report,self.reference)["observed"]["appearance"]
        self.assertEqual(result["matches"],0)
        self.assertIsNone(result["median_iou"])
        for change in ({"status":"failed"},{"source":"other"},{"hz":2},{"frames":[]}):
            with self.assertRaises(ValueError):
                compare(self.report | change,self.reference)
        self.report["frames"][5]["timestamp"] += .1
        with self.assertRaises(ValueError):
            compare(self.report,self.reference)

    def test_gate_clears_on_miss_and_waits_for_three_fresh_hits(self):
        self.report["frames"][9]["items"] = []
        result = compare(self.report,self.reference)
        gate = result["observed"]["motion"]["scripted_gate"]["180"]
        self.assertIn(1700,gate["eligible_at_ms"])
        self.assertFalse({1900,2100,2300}.intersection(gate["eligible_at_ms"]))
        self.assertIn(2500,gate["eligible_at_ms"])
        self.assertEqual(gate["visible_ms"]+gate["unnamed_ms"],3500)
        slow = result["one_hz"]["motion"]["scripted_gate"]["180"]
        self.assertEqual(slow["visible_ms"],690)

    def test_timeline_contains_only_time_ids_and_decision(self):
        from motion_audit import timeline
        cases = timeline(self.report,compare(self.report,self.reference))
        self.assertEqual(len(cases),9)
        self.assertEqual(cases[0]["rows"][0],[100,1,1,1,False])
        self.assertEqual(cases[0]["rows"][2],[500,1,1,1,True])
        self.assertEqual([r[0] for r in cases[-1]["rows"]],[900,1900,2900])
        self.assertNotIn("appearance",str(cases))

    def test_weak_box_can_bridge_one_miss_without_issuing_evidence(self):
        self.report.update(proposal_floor=.2, threshold=.4)
        frames = self.report["frames"]
        for frame in frames:
            frame["weak"] = []
        proposal = {"box":[10,10,60,60],"score":.2}
        frames[9].update(items=[],weak=[proposal])
        def run():
            return compare(self.report,self.reference)["weak_continuation"]["overlap"]
        result = run()
        self.assertEqual(result["changes"],0)
        self.assertIsNone(result["sequence"][9])
        self.assertEqual(result["bridges"],[dict(index=9,track=1,on_reference=True)])
        self.assertNotIn(2300,result["scripted_gate"]["180"]["eligible_at_ms"])
        frames[10].update(items=[],weak=[proposal])
        self.assertEqual(len(run()["bridges"]),1)
        self.assertEqual(run()["changes"],1)
        frames[9]["weak"] = [proposal,proposal]
        self.assertEqual(run()["bridges"],[])
        frames[9]["weak"] = [proposal | {"score":.4}]
        with self.assertRaises(ValueError):
            run()

    def test_weak_box_never_starts_or_crosses_an_epoch(self):
        from motion_audit import replay
        frames = self.report["frames"]
        for frame in frames:
            frame["weak"] = [{"box":[10,10,60,60],"score":.399}]
        frames[0]["items"] = frames[9]["items"] = []
        result = replay(frames,self.reference["boxes"],"motion",bridge=True,cut=9)
        self.assertEqual(result["bridges"],[])
        self.assertEqual(result["sequence"][1],1)

    def test_camera_jitter(self):
        self.report["frames"][8]["timestamp"]=1.741
        self.assertEqual(compare(self.report,self.reference)["observed"]["motion"]["matches"],18)
        self.report["frames"][8]["timestamp"]=1.751
        with self.assertRaises(ValueError):
            compare(self.report,self.reference)
