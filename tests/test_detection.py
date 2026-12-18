import importlib.util
import unittest


available = all(importlib.util.find_spec(name) for name in ("numpy", "PIL", "onnxruntime"))


@unittest.skipUnless(available, "Install detector.lock for offline detector tests")
class DetectionTest(unittest.TestCase):
    def test_wide_pen_restores_source_pixels_and_counts_edges(self):
        from PIL import Image
        from unittest.mock import Mock
        from proposal_probe import animal_frame, Proposal, run
        from regions import WIDE_PEN
        detector = Mock(forward_ms=[100])
        detector.detect.return_value = [Proposal((1060,600,1152,720),.9)]
        result = animal_frame(detector,Image.new("RGB",(1280,720)),
                              [[1092,600,1184,720],[1200,100,1280,180]],WIDE_PEN)
        self.assertEqual(detector.detect.call_args.args[0].size,(1152,720))
        self.assertEqual(result["predictions"][0]["box"],(1092,600,1184,720))
        self.assertEqual((result["contained"],result["strong"]["misses"]),(1,1))
        with self.assertRaisesRegex(ValueError,"one pen region"):
            run(None,[],pen=True,wide_pen=True)

    def test_displaced_proposal_is_only_a_warning(self):
        from unittest.mock import Mock
        from detection import Detector, Proposal
        from PIL import Image
        detector = Detector.__new__(Detector)
        detector._forward = Mock(return_value=(None,(0,0,300,300)))
        detector.decode = Mock(return_value=[((0,0,60,80),.9),((8,0,68,80),.4)])
        warnings = set()
        self.assertEqual(detector.detect(Image.new("RGB",(300,300)),warnings=warnings),
                         [Proposal((0,0,60,80),.9)])
        self.assertEqual(warnings,{(0,0,60,80)})
        with self.assertRaisesRegex(ValueError,"single view"):
            detector.detect(Image.new("RGB",(300,300)),tiled=True,warnings=set())
        self.assertEqual(detector._forward.call_count,1)

    def test_bounded_tile_log_before_cross_view_suppression(self):
        from unittest.mock import Mock
        from detection import Detector, Proposal
        from PIL import Image
        detector = Detector.__new__(Detector)
        detector._forward = Mock(return_value=(None,(0,0,300,300)))
        detector.decode = Mock(side_effect=[
            [((0,0,90,90),.7)], [((0,0,135,135),.8)], [], [], []])
        log = []
        result = detector.detect(Image.new("RGB",(300,300)),tiled=True,view_log=log)
        self.assertEqual(result,[Proposal((0,0,90,90),.8)])
        self.assertEqual([len(v["predictions"]) for v in log],[1,1,0,0,0])
        self.assertEqual(log[0]["predictions"][0]["score"],.7)
        self.assertEqual(detector._forward.call_count,5)
        detector.decode.side_effect = [[((0,0,90,90),.5)]*9]
        log = []
        detector.detect(Image.new("RGB",(300,300)),view_log=log)
        self.assertTrue(log[0]["truncated"])
        self.assertEqual(len(log[0]["predictions"]),8)

    def test_single_view_preserves_original_coordinates_and_counts_outside_miss(self):
        from PIL import Image
        from unittest.mock import Mock
        from proposal_probe import animal_frame, Proposal
        detector = Mock(forward_ms=[50])
        detector.detect.return_value = [Proposal((10,10,60,60),.7)]
        result = animal_frame(detector, Image.new("RGB",(300,200)),
                              [(110,30,160,80),(0,0,50,50)], (100,20,200,120))
        self.assertEqual(detector.detect.call_count,1)
        self.assertEqual(detector.detect.call_args.args[0].size,(100,100))
        self.assertEqual(result["contained"],1)
        self.assertEqual(result["strong"]["hits"],1)
        self.assertEqual(result["strong"]["misses"],1)
        self.assertEqual(result["predictions"][0]["box"],(110,30,160,80))

    def test_extra_boxes_keep_strong_matches_and_count_duplicates(self):
        from proposal_probe import score_bands
        a,b,c = [(x,0,x+50,50) for x in (0,60,120)]
        proposals = [{"box":box, "score":score} for box,score in
                     [(a,.4),(a,.3),(b,.2),(c,.399),(c,.19)]]
        result = score_bands([a,b],proposals)
        self.assertEqual(result["strong"]["hits"],1)
        self.assertEqual(result["combined"]["hits"],2)
        self.assertEqual(result["additional_hits"],1)
        self.assertEqual(result["duplicates"],1)
        self.assertEqual(result["unmatched_weak"],1)
        self.assertEqual(score_bands([],proposals)["unmatched_weak"],3)

    def test_central_strip_coordinates_and_budget(self):
        from detection import views, source_box
        full, *strip = views(1280, 720, tight=True)
        self.assertEqual(full, (0, 0, 1280, 720))
        self.assertEqual(len(strip), 4)
        self.assertEqual([r[0] for r in strip], [0, 277, 555, 832])
        self.assertEqual(strip[-1], (832, 136, 1280, 584))
        for region in strip:
            self.assertEqual(source_box((0, 0, 640, 640), (0, 0, 640, 640), region), region)
        self.assertEqual(views(1280, 720, tiled=True)[1], (0, 0, 854, 480))
        with self.assertRaises(ValueError):
            views(1280, 720, tiled=True, tight=True)

    def test_forward_times_exclude_guard_and_reset_each_image(self):
        from unittest.mock import Mock, patch
        from PIL import Image
        from detection import Detector, MEGADETECTOR

        detector = Detector.__new__(Detector)
        detector.checksum = MEGADETECTOR
        detector.input_name = "image"
        detector.workspace = None
        detector.check_enabled = Mock()
        detector.session = Mock()
        detector.session.run.return_value = [[[]]]
        image = Image.new("RGB", (128, 72))
        with patch("detection.prepare", return_value=(None, None)), \
                patch("detection.time.monotonic", side_effect=[1, 1.1, 3, 3.2] + [4, 4.05] * 4):
            detector.detect(image)
            self.assertEqual(detector.forward_ms, [100])
            detector.detect(image, tiled=True)
            self.assertEqual(detector.forward_ms, [200, 50, 50, 50, 50])
            self.assertEqual(detector.check_enabled.call_count, 6)

    def test_letterbox_and_tile_mapping(self):
        from detection import prepare, source_box
        from PIL import Image

        tensor, padding = prepare(Image.new("RGB", (1920, 1080)))
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(padding, (0, 140, 640, 360))
        self.assertEqual(source_box((0, 138, 640, 505), padding, (0, 0, 1920, 1080)),
                         (0, 0, 1920, 1080))
        self.assertEqual(source_box((320, 320, 640, 500), padding, (640, 360, 1920, 1080)),
                         (1280, 720, 1920, 1080))

    def test_track_sampling_is_one_to_one_and_scoped_to_adjacent_frames(self):
        from detect_recording import TrackSampler
        from detection import Proposal, suppress
        from PIL import Image

        sampler = TrackSampler()
        first = Proposal((20, 20, 50, 50), .85)
        nearby = Proposal((21, 20, 51, 50), .6)
        self.assertEqual(suppress([nearby, first]), [first])
        self.assertEqual(sampler.associate([first]), [1])
        image = Image.new("RGB", (200, 150), (80, 80, 80))
        self.assertFalse(sampler.duplicate(1, image))
        self.assertEqual(sampler.associate([nearby, first]), [2, 1])
        changed = Image.new("RGB", (200, 150), (81, 80, 80))
        self.assertTrue(sampler.duplicate(1, changed))
        self.assertFalse(sampler.duplicate(2, changed))
        sampler.associate([])
        self.assertEqual(sampler.associate([first]), [3])
        self.assertFalse(sampler.duplicate(3, image))

    def test_refuse_unpinned_weights(self):
        from detection import Detector

        with self.assertRaisesRegex(ValueError, "pinned model"):
            Detector(__file__)

    def test_motion_review_segments_end_at_occlusion_or_miss(self):
        from detect_recording import TrackSampler
        from detection import Proposal
        sampler = TrackSampler("motion")
        first = Proposal((10,10,60,60), .8)
        other = Proposal((20,10,70,60), .8)
        original = sampler.associate([first])
        self.assertEqual(sampler.associate([first]), original)
        crossing = sampler.associate([first, other])
        self.assertEqual(sampler.blocked, set(crossing))
        after = sampler.associate([first])
        self.assertTrue(set(original+crossing).isdisjoint(after))
        sampler.associate([])
        self.assertNotEqual(after, sampler.associate([first]))

    def test_rear_comparison_keeps_full_view_and_merges_duplicates(self):
        from unittest.mock import Mock
        from PIL import Image
        from detection import Proposal
        from detector_sweep import rear_comparison

        detector = Mock(forward_ms=[24])
        left = Proposal((100, 50, 200, 140), .55)
        rear = Proposal((500, 150, 600, 250), .35)
        detector.detect.side_effect = [[left, rear], [Proposal((148, 150, 248, 250), .65)]]
        targets = [left.box, rear.box]
        with self.assertRaises(ValueError):
            rear_comparison(Image.new("RGB", (640, 360)), detector, targets)
        report = rear_comparison(Image.new("RGB", (1280, 720)), detector, targets)
        self.assertEqual(detector.detect.call_count, 2)
        self.assertEqual(report["forward_ms"], [24, 24])
        self.assertEqual(report["rear"]["detections"][0]["box"], rear.box)
        self.assertEqual(report["full"]["comparison"][4]["hits"], 1)
        self.assertEqual(report["rear"]["comparison"][4]["missed"], [0])
        self.assertEqual(report["combined"]["comparison"][4]["hits"], 2)
        self.assertEqual(len(report["combined"]["detections"]), 2)

    def test_alternate_classes_use_independent_suppression(self):
        from proposal_probe import Candidate, compare
        targets = [(0, 0, 100, 100)]
        broad = Candidate((35, 0, 135, 100), .9, "Animal", .001)
        exact = Candidate(targets[0], .2, "Goat", .2)
        result = compare(targets, [broad, exact])
        self.assertEqual(result["goat"][0]["hits"], 1)
        self.assertEqual(result["pooled"][0]["hits"], 0)
        self.assertEqual(result["pooled"][0]["unmatched"], 1)


@unittest.skipUnless(available, "Install detector.lock for vectorized coordinate checks")
class RawTest(unittest.TestCase):
    def test_restore_rounded_boxes_before_comparing_scores(self):
        import numpy as np
        from raw_proposals import raw_metrics
        from detection import source_box
        padding = (0,140,640,360)
        region = (100,200,1380,920)
        boxes = np.array([[1.25,142,17,177],[1.25,142,17,177],[600,210,680,550],[6,3,18,15]])
        targets = [source_box(boxes[i],padding,region) for i in (0,2)] + [(140,240,150,250)]
        result = raw_metrics(boxes,np.array([.9,.6,.12,.99]),np.array([0,.6,.12,.99]),padding,region,targets)
        self.assertEqual(result[0],dict(anchors=2,best_iou=1.,raw=.9,after_size=.6))
        self.assertEqual(result[1],dict(anchors=1,best_iou=1.,raw=.12,after_size=.12))
        self.assertEqual(result[2],dict(anchors=0,best_iou=0.,raw=0.,after_size=0.))

    def test_inclusive_iou_and_invalid_values(self):
        import numpy as np
        from raw_proposals import raw_metrics
        boxes = np.array([[0,0,50,50],[0,0,49,50]])
        def metrics(scores):
            return raw_metrics(boxes,scores,scores,(0,0,640,640),(0,0,640,640),[(0,0,100,50)])
        self.assertEqual(metrics(np.array([.1,.9]))[0]["raw"],.1)
        for scores in (np.array([.1]),np.array([np.nan,.2])):
            with self.assertRaises(ValueError):
                metrics(scores)

    def test_raw_probe_requires_frozen_session_before_image_access(self):
        import sqlite3
        from raw_proposals import verify
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE dataset_roles(kind,identifier,split)")
        for role in ("holdout","validation"):
            db.execute("INSERT INTO dataset_roles VALUES ('session',?,?)",("a"*64,role))
            with self.assertRaisesRegex(ValueError, "training images"):
                verify(db, {"source":"a"*64})
            db.execute("DELETE FROM dataset_roles")
        with self.assertRaisesRegex(ValueError,"Invalid receipt"):
            verify(db, {"source":"../unsafe"})
