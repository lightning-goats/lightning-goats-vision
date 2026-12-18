from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch


@skipUnless(all(find_spec(name) for name in ("numpy","PIL","onnxruntime")), "Detector dependencies required")
class SampleProbeTests(TestCase):
    def test_stale_or_unhealthy_check_cannot_start_extraction(self):
        import head_sample_probe as probe
        with patch.multiple(probe, SnapshotGuard=Mock(), available=Mock(), healthy=lambda _:False,
                            public_stats=Mock(), cohort=Mock()) as _:
            with self.assertRaisesRegex(RuntimeError,"OBS"):
                probe.run(None)
            probe.cohort.assert_not_called()

    def test_results_exclude_features_and_discard_changed_reviews(self):
        import head_sample_probe as probe
        import numpy as np
        row = dict(source="fixture",targets=[[0,0,20,20]],frame_size=[100,100])
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            (root/"local/models").mkdir(parents=True)
            (root/"local/models/mdv6.onnx").write_bytes(b"fixture")
            trace = root/"trace"
            trace.write_text('[{"cat":"Node","args":{"provider":"CUDAExecutionProvider","op_name":"Conv"}}]')
            session = Mock()
            session.end_profiling.return_value = str(trace)
            cohort = Mock(side_effect=[[row],[row],[row],[]])
            batch = [(np.zeros((2,128),dtype=np.float32),np.array([1.,0.]))]*3
            stack.enter_context(patch.multiple(probe, ROOT=root, SnapshotGuard=Mock(), available=Mock(),
                healthy=lambda _:True, public_stats=Mock(), cohort=cohort, instrument=lambda _: (b"graph",[]),
                create_session=Mock(return_value=session), verify=lambda *_:(None,None),
                prepare=lambda _:(None,None), sample=Mock(return_value=batch)))
            report = probe.run(None)
            self.assertEqual(report["frames"],[dict(source="fixture",targets=1,
                levels=[dict(positive=1,negative=1,bytes=1040)]*3)])
            with self.assertRaisesRegex(ValueError,"Changed reviews"):
                probe.run(None)
