from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from head_pipe import LIMIT, pack, optimize


@skipUnless(find_spec("numpy"),"NumPy required")
class HeadPipeTests(TestCase):
    def setUp(self):
        import numpy as np
        rng = np.random.default_rng(1729)
        def values(*shape):
            return rng.normal(size=shape).astype(np.float32)
        self.heads = [(values(3,128),values(3)) for _ in range(3)]
        self.samples = [[(values(10,128),np.array([0.]*8+[1.,float(i==1)])) for i in range(3)]
                        for _ in range(2)]
        for frame in self.samples:
            frame[2][1][:] = 0

    def test_exact_agreement_with_offline_optimizer_and_sparse_fallback(self):
        from head_optimizer import fit_level
        report = optimize(pack(self.samples,self.heads),lambda:None)
        for i,head in enumerate(self.heads):
            values,stats = fit_level([s[i] for s in self.samples],head,lambda:None)
            self.assertEqual(report["parameters"][i],values)
            self.assertEqual(report["levels"][i],stats)
        self.assertIsNone(report["parameters"][2])

    def test_invalid_transfers_and_pause(self):
        data = pack(self.samples,self.heads)
        for bad in (b"",data[:-1],b"x"+data[1:],data+b"x",bytes(LIMIT+1)):
            with self.assertRaises(ValueError):
                optimize(bad,lambda:None)
        with self.assertRaisesRegex(RuntimeError,"paused"):
            optimize(data,Mock(side_effect=RuntimeError("paused")))
        for batches in ([],self.samples*11,[self.samples[0][:2]]):
            with self.assertRaises(ValueError):
                pack(batches,self.heads)
        for bad in (float("nan"),2.):
            self.samples[0][0][1][0]=bad
            with self.assertRaises(ValueError):
                optimize(pack(self.samples,self.heads),lambda:None)

    def test_no_positive_samples(self):
        for frame in self.samples:
            for _,y in frame:
                y[:]=0
        with self.assertRaisesRegex(ValueError,"No trainable"):
            optimize(pack(self.samples,self.heads),lambda:None)

    @skipUnless(all(find_spec(n) for n in ("onnxruntime","PIL")),"Detector dependencies required")
    def test_guard_failure_prevents_reading_model(self):
        import staged_rehearsal as stage
        with patch.object(stage,"instrument") as instrument:
            with self.assertRaisesRegex(RuntimeError,"disabled"):
                stage.run(Mock(side_effect=RuntimeError("disabled")))
            instrument.assert_not_called()
