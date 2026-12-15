from importlib.util import find_spec
from unittest import TestCase, skipUnless

available = all(find_spec(name) for name in ("numpy","PIL","onnxruntime"))


@skipUnless(available,"Detector dependencies required")
class FeatureTests(TestCase):
    def test_letterbox_padding_clipping_and_empty(self):
        import numpy as np
        from detector_features import overlaps
        boxes = np.array([[160,230,480,410],[160,0,480,410],[0,0,640,100],[0,0,640,640]])
        padding = (0,140,640,360)
        scores = overlaps(boxes,padding,[[0,.5,.5,.5,.5],[0,.5,.5,1,1]])
        np.testing.assert_allclose(scores,[[1,2/3,0,.25],[.25,.375,0,1]])
        self.assertEqual(overlaps(boxes,padding,[]).shape,(0,4))

    def test_feature_order_and_wrong_head_rejected(self):
        import numpy as np
        from detector_features import unpack
        values = np.zeros((1,128,2,2))
        values[0,2] = [[1,2],[3,4]]
        matrix = np.zeros((3,128))
        matrix[0,2] = 2
        logits = np.zeros((1,4,3))
        logits[0,:,0] = [2,4,6,8]
        outputs = [None,np.zeros((1,4,4)),logits,values]
        heads = [(matrix,np.zeros(3))]
        _,features,levels,error = unpack(outputs,heads)
        self.assertEqual(features[:,2].tolist(),[1,2,3,4])
        self.assertEqual(levels.tolist(),[0]*4)
        self.assertEqual(error,0)
        for invalid in (3.5,float("nan")):
            logits[0,0,0] = invalid
            with self.assertRaisesRegex(ValueError,"mismatch"):
                unpack(outputs,heads)

    def test_sampling_excludes_ambiguous_matches_and_handles_empty_frames(self):
        import numpy as np
        from goat_head import sample
        values = np.zeros((1,128,2,2))
        values[0,0] = [[1,2],[3,4]]
        boxes = np.array([[[0,0,100,100],[0,0,40,100],[0,0,10,10],[40,40,60,60]]])
        outputs = [None,boxes,np.zeros((1,4,3)),values]
        heads = [(np.zeros((3,128)),np.zeros(3))]
        for labels,indices in (([],[1,2,3,4]),([[0,.5,.5,1,1]],[1,3,4])):
            (x,y), = sample(outputs,heads,(0,0,100,100),labels,np.random.default_rng(1))
            self.assertEqual(x[:,0].tolist(),indices)
            self.assertEqual(y.sum(),len(labels))

    def test_optimizer_arithmetic_and_pause_on_tiny_synthetic_arrays(self):
        import numpy as np
        from goat_head import fit_level
        from unittest.mock import Mock
        rows = [(np.array([[1.,2.],[-1.,2.]]),np.array([1.,0.]))]
        original = np.zeros((3,2)),np.zeros(3)
        checkpoint = Mock(side_effect=RuntimeError("paused"))
        with self.assertRaisesRegex(RuntimeError,"paused"):
            fit_level(rows,original,checkpoint)
        vector,stats = fit_level(rows,original,lambda:None)
        self.assertTrue(stats["adapted"])
        self.assertGreater(vector[0],0)
        self.assertAlmostEqual(vector[1],0)
        self.assertEqual(vector,fit_level(rows,original,lambda:None)[0])
        self.assertIsNone(fit_level([(rows[0][0],np.zeros(2))],original,lambda:None)[0])

    def test_validation_counts_spurious_boxes_and_clipping(self):
        import numpy as np
        from goat_head import measure, decode_view
        final = np.array([[[160,230,480,410,.8,0],[160,230,480,410,.7,0],
                           [0,0,100,100,.9,0],[0,140,40,180,.9,1]]])
        for rows in ([],[[0,.5,.5,.5,.5]]):
            counts = measure(decode_view(final,(0,140,640,360),(0,0,1280,720)),(1280,720),rows)["counts"]
            self.assertEqual(counts['hits'],len(rows))
            self.assertEqual(counts['empty_detections'],1-len(rows))
            self.assertEqual(counts['empty_flagged'],1-len(rows))

    def test_pairing_tracks_swaps_and_rejects_different_scenes(self):
        from goat_head import compare_frames, measure, Proposal
        labels = [[0,.1,.1,.02,.02],[0,.5,.5,.2,.2],[0,.8,.8,.2,.2]]
        a,b,c = [Proposal(box,.9) for box in ((90,90,110,110),(400,400,600,600),(700,700,900,900))]
        def frame(props):
            row = measure(props,(1000,1000),labels)
            return dict(annotation="v1",full=row,tiled=row)
        base = {"x":frame([a,b])}
        candidate = {"x":frame([b,c])}
        pair = compare_frames(base,candidate)["tiled"]
        self.assertEqual([pair[k] for k in ("gained","lost","both","neither")],[1,1,1,0])
        self.assertEqual(pair["baseline"]["small_hits"],1)
        self.assertEqual(pair["candidate"]["small_hits"],0)
        self.assertEqual(pair["candidate"]["group_hits"],2)
        self.assertEqual(pair["candidate"]["larger"],2)
        with self.assertRaises(ValueError):
            compare_frames(base,{"y":frame([b])})
        with self.assertRaises(ValueError):
            compare_frames(base,{"x":frame([b]) | {"annotation":"v2"}})

    def test_private_end_to_end_with_disposable_graph_and_fake_device(self):
        from contextlib import ExitStack
        from io import BytesIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        from PIL import Image
        import goat_head as head
        import numpy as np
        buf = BytesIO()
        Image.new("RGB",(66,66)).save(buf,"JPEG")
        labels = [[0,.5,.5,1,1]]
        def inputs(store,manifest,split):
            self.assertIn(split,("train","validation"))
            return [(buf.getvalue(),labels)]
        with TemporaryDirectory() as folder, ExitStack() as ctx:
            root = Path(folder)
            (root/"local/models").mkdir(parents=True)
            (root/"local/models/mdv6.onnx").write_bytes(b"original")
            def device(model,*args):
                session = Mock()
                trace = root/"sample.json"
                trace.write_text('[{"cat":"Node","args":{"provider":"CUDAExecutionProvider","op_name":"Conv"}}]')
                session.end_profiling.return_value = str(trace)
                final = np.array([[[0,0,640,640,.9,0]]]) if model==b"new" else np.zeros((1,0,6))
                maps = np.zeros((1,128,1,2))
                maps[0,0,0,0] = 1
                boxes = np.array([[[0,0,640,640],[0,0,12,12]]*3])
                session.run.return_value = [final,boxes,np.zeros((1,6,3)),maps,maps,maps]
                return session
            ctx.enter_context(patch("profile_trial.available"))
            ctx.enter_context(patch("snapshot_review.SnapshotGuard"))
            heads = [(np.zeros((3,128)),np.zeros(3))]*3
            ctx.enter_context(patch.multiple(head,ROOT=root,examples=inputs,collection_allowed=lambda:True,
                                             obs_running=lambda:False,create_session=device,
                                             instrument=lambda w:(b"features",heads),apply=lambda w,p:b"new"))
            result = head.run(None,{"version":"fixture"},lambda:None)
            self.assertEqual(result["validation"]["full"]["candidate"]["hits"],1)
            self.assertEqual(result["validation"]["full"]["baseline"]["hits"],0)
            self.assertEqual(result["validation"]["tiled"]["gained"],1)
            self.assertEqual(result["validation"]["tiled"]["candidate"]["unmatched"],4)
            self.assertEqual(len(result["traces"]),3)
            self.assertEqual(len(result["parameters"][0]),129)
            from dashboard import detector_comparison
            import json
            path = root/"job.json"
            job = dict(kind="goat-head",state="completed",updated="2026-12-15T12:00:00Z",
                       validation=result["validation"],parameters="private")
            path.write_text(json.dumps(job))
            report = detector_comparison(root)
            self.assertEqual(report["tiled"]["candidate"]["hits"],1)
            self.assertEqual(report["full"]["candidate"]["unmatched"],0)
            self.assertEqual(report["full"]["candidate"]["overlap_targets"],0)
            self.assertEqual(report["tiled"]["candidate"]["disjoint_predictions"],0)
            self.assertEqual(report["full"]["candidate"]["clear_hits"],1)
            job["validation"]["full"]["candidate"]["clear_hits"]=2
            path.write_text(json.dumps(job))
            self.assertIsNone(detector_comparison(root))
            job["validation"]["full"]["candidate"]["clear_hits"]=1
            self.assertNotIn("private",json.dumps(report))
            job["validation"]["tiled"]["candidate"]["overlap_targets"]=1
            path.write_text(json.dumps(job))
            self.assertIsNone(detector_comparison(root))
            job["validation"]["tiled"]["candidate"]["overlap_targets"]=0
            job["validation"]["tiled"]["lost"]=4
            path.write_text(json.dumps(job))
            self.assertIsNone(detector_comparison(root))
