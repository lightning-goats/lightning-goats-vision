from importlib.util import find_spec
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import gpu_benchmark as bench
import pascal_probe
from recognition import run
from recognition_demo import fixture
from dashboard import inference_status


class ProbeTest(unittest.TestCase):
    def test_importer_status_is_bounded_and_expires(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "status.json"
            self.assertEqual(inference_status(path)["state"], "unavailable")
            record = {"updated": datetime.now(UTC).isoformat(), "state": "processed",
                      "backend": "cuda", "cuda_convolutions": 50, "sensitive": "ignore",
                      "forward_ms": 123, "inserted": 0, "proposals": 2}
            path.write_text(json.dumps(record))
            self.assertNotIn("sensitive", inference_status(path))
            self.assertFalse(inference_status(path)["stale"])
            self.assertEqual(inference_status(path)["cuda_convolutions"], 50)
            self.assertEqual(inference_status(path)["forward_ms"], 123)
            self.assertEqual(inference_status(path)["inserted"], 0)
            record["updated"] = (datetime.now(UTC)-timedelta(hours=1)).isoformat()
            path.write_text(json.dumps(record))
            self.assertTrue(inference_status(path)["stale"])

    @unittest.skipUnless(all(find_spec(n) for n in ("PIL", "onnxruntime", "numpy")), "Optional ONNX environment")
    def test_gpu_default_and_stream_guard(self):
        from detection import Detector
        from inspect import signature
        self.assertEqual(signature(Detector).parameters["backend"].default, "cuda")
        with patch("detection.obs_running", return_value=True), patch("detection.collection_allowed", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "OBS"):
                Detector.check_enabled(SimpleNamespace(backend="cuda", snapshot_guard=None))
            with self.assertRaisesRegex(RuntimeError, "OBS"):
                Detector.check_enabled(SimpleNamespace(backend="cpu", snapshot_guard=None))
            guard = Mock()
            Detector.check_enabled(SimpleNamespace(backend="cuda", snapshot_guard=guard))
            guard.assert_called_once()

    def test_reference_inference_and_disagreement(self):
        manifest, embeddings, _ = fixture()
        model = run(manifest, embeddings, {"minimum_similarity": .7, "margin": .12}, "demo")

        def reference(values):
            self.assertEqual(len(values), 66)
            return [sum(values[i+k] * values[j+k] for k in range(6))
                    for i in range(30, 66, 6) for j in range(0, 30, 6)]

        result = pascal_probe.probe(model, forward=reference)
        self.assertEqual(result["scores"], 30)
        self.assertEqual(result["decisions"], 6)
        for bad in ([], [0.] * 30, [float("nan")] * 30):
            with self.assertRaises(ValueError):
                pascal_probe.probe(model, forward=lambda values: bad)

    def test_guard_and_profiling(self):
        with patch.object(bench, "obs_running", return_value=True), \
                patch.object(bench, "collection_allowed", return_value=True), \
                patch.object(bench, "telemetry") as query:
            with self.assertRaisesRegex(RuntimeError, "OBS"):
                bench.run(None, 1, {}, None)
            query.assert_not_called()
        node = lambda provider, op: {"cat": "Node", "args": {"provider": provider, "op_name": op}}
        cpu = node("CPUExecutionProvider", "Conv")
        copy = node("CUDAExecutionProvider", "MemcpyFromHost")
        with self.assertRaisesRegex(RuntimeError, "no CUDA convolution"):
            bench.trace_summary([cpu, copy])
        cuda = node("CUDAExecutionProvider", "FusedConv")
        with self.assertRaisesRegex(RuntimeError, "outside CUDA"):
            bench.trace_summary([copy, cuda, cpu])
        trace = bench.trace_summary([copy, cuda, node("CPUExecutionProvider", "Shape")])
        self.assertEqual(trace["convolutions"]["CUDAExecutionProvider"], 1)
        self.assertEqual(trace["nodes"]["CUDAExecutionProvider"], 2)

    def test_interval_requires_thermal_headroom(self):
        initial = {"cpu_c": 80, "critical_c": 100, "throttle_total": 50}
        gpu = {"gpu_c": 75, "free_mib": 3400}
        with patch.object(bench, "idle"), patch.object(bench, "cpu_state", return_value=initial) as state:
            self.assertEqual(bench.check_interval(initial, gpu), initial)
            with self.assertRaises(RuntimeError):
                bench.check_interval(initial, gpu | {"gpu_c": 80})
            state.return_value = initial | {"throttle_total": 51}
            with self.assertRaises(RuntimeError):
                bench.check_interval(initial, gpu)

    def test_empty_and_duplicate_box_outputs_cannot_pass(self):
        a = SimpleNamespace(box=(10, 10, 110, 110), score=.8)
        b = SimpleNamespace(box=(500, 10, 600, 110), score=.75)
        self.assertEqual(bench.compare_boxes([a,b], [b,a])["matched"], 2)
        for ref, result in (([], []), ([a], []), ([a,b], [a,a]), ([a], [SimpleNamespace(box=a.box, score=.5)])):
            with self.assertRaises(ValueError):
                bench.compare_boxes(ref, result)

    @unittest.skipUnless(all(find_spec(n) for n in ("PIL", "onnxruntime", "numpy")), "Optional ONNX environment")
    def test_refuse_cpu_fallback(self):
        import detection
        ort = Mock()
        with patch.object(detection, "ort", ort):
            ort.get_available_providers.return_value = ["CPUExecutionProvider"]
            with self.assertRaisesRegex(RuntimeError, "no CUDA"):
                detection.create_session(b"test", "cuda")
            ort.InferenceSession.assert_not_called()
            ort.get_available_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            session = ort.InferenceSession.return_value
            session.get_providers.return_value = ["CPUExecutionProvider"]
            with self.assertRaisesRegex(RuntimeError, "silent fallback"):
                detection.create_session(b"test", "cuda")
            session.get_providers.return_value = ort.get_available_providers.return_value
            self.assertEqual(detection.create_session(b"test", "cuda"), session)
            session.disable_fallback.assert_called_once()
