"""Pinned ONNX animal detectors. CUDA by default, CPU only on explicit request."""

import ast
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

from regions import iou
from gpu_trace import trace_summary
from host_pressure import obs_running
from vision_control import collection_allowed


OPEN_IMAGES = "049523517a23eece99f654cb4ccce8568df8881fdc16b7b457986733a60bedba"
MEGADETECTOR = "c00ad2ae8213c1d108dfdb91269f9dbcf50590f70d902c1a29183829dac5d4e5"
INPUT_SIZE = 640


@dataclass(frozen=True)
class Proposal:
    # Source pixels, with exclusive right and bottom edges.
    box: tuple[int, int, int, int]
    score: float


def suppress(proposals, threshold=0.45):
    selected = []
    for proposal in sorted(proposals, key=lambda p: p.score, reverse=True):
        if all(iou(proposal.box, kept.box) < threshold for kept in selected):
            selected.append(proposal)
    return selected


def prepare(image):
    scale = INPUT_SIZE / max(image.size)
    width, height = (round(d * scale) for d in image.size)
    left, top = (INPUT_SIZE - width) // 2, (INPUT_SIZE - height) // 2
    canvas = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), (114, 114, 114))
    canvas.paste(image.resize((width, height), Image.Resampling.BILINEAR), (left, top))
    array = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)
    return np.ascontiguousarray(array[None] / 255.0), (left, top, width, height)


def source_box(corners, padding, region):
    left_edge, top_edge, right_edge, bottom_edge = map(float, corners)
    left, top, width, height = padding
    x1, y1, x2, y2 = region
    sx, sy = (x2 - x1) / width, (y2 - y1) / height
    return (max(x1, round(x1 + (left_edge - left) * sx)),
            max(y1, round(y1 + (top_edge - top) * sy)),
            min(x2, round(x1 + (right_edge - left) * sx)),
            min(y2, round(y1 + (bottom_edge - top) * sy)))


def views(width, height, *, tiled=False, tight=False):
    """Always retain the full view. The optional central strip is a saved-image trial."""
    regions = [(0, 0, width, height)]
    if tight:
        if tiled:
            raise ValueError("Choose one tile layout")
        side = min(height, max(1, round(width * .35)))
        top = (height - side) // 2
        for index in range(4):
            x = round(index * (width - side) / 3)
            regions.append((x, top, x + side, top + side))
    elif tiled:
        regions.extend((x, y, x + width - width // 3, y + height - height // 3)
                       for x in (0, width // 3) for y in (0, height // 3))
    return regions


def create_session(weights, backend, profile_prefix=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if profile_prefix is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_prefix)
    if backend == "cpu":
        return ort.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
    if backend != "cuda":
        raise ValueError("Unknown inference backend")
    provider = "CUDAExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError("This ONNX Runtime has no CUDA provider")
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")
    settings = {"device_id": 0, "gpu_mem_limit": 1024**3,
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC", "cudnn_conv_use_max_workspace": "0"}
    session = ort.InferenceSession(weights, options, providers=[(provider, settings), "CPUExecutionProvider"])
    if session.get_providers()[:1] != [provider]:
        raise RuntimeError("CUDA provider initialization failed. Refusing silent fallback")
    session.disable_fallback()
    return session


class Detector:
    def __init__(self, path, *, backend="cuda", profile_prefix=None, snapshot_guard=None):
        weights = Path(path).read_bytes()
        self.checksum = sha256(weights).hexdigest()
        if self.checksum not in (OPEN_IMAGES, MEGADETECTOR):
            raise ValueError("Expected a pinned model from the M2 guide")
        self.backend = backend
        self.snapshot_guard = snapshot_guard
        self.check_enabled()
        self.trace = None
        self.workspace = None
        if backend == "cuda" and profile_prefix is None:
            self.workspace = TemporaryDirectory(prefix="goat-detector-")
            profile_prefix = Path(self.workspace.name) / "trace"
        self.session = create_session(weights, backend, profile_prefix)
        self.input_name = self.session.get_inputs()[0].name
        if self.checksum == OPEN_IMAGES:
            classes = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])
            self.class_id = next(index for index, name in classes.items() if name == "Goat")
            self.category = "Goat"
        else:
            self.class_id = 0
            self.category = "animal"

    def check_enabled(self):
        if not collection_allowed():
            raise RuntimeError("Vision disabled")
        if obs_running() and (self.backend != "cuda" or self.snapshot_guard is None):
            raise RuntimeError("OBS is running. Only guarded CUDA still detection is allowed")
        if self.snapshot_guard is not None:
            self.snapshot_guard()

    def decode(self, prediction, threshold):
        if self.checksum == MEGADETECTOR:
            for left, top, right, bottom, score, label in prediction:
                if score >= threshold and label == self.class_id:
                    yield (left, top, right, bottom), float(score)
        else:
            scores = prediction[4 + self.class_id]
            for index in np.flatnonzero(scores >= threshold):
                cx, cy, w, h = prediction[:4, index]
                corners = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                yield corners, float(scores[index])

    def _forward(self, image, region):
        self.check_enabled()
        tensor, padding = prepare(image.crop(region))
        started = time.monotonic()
        prediction = self.session.run(None, {self.input_name: tensor})[0][0]
        self.forward_ms.append(round((time.monotonic() - started) * 1000, 2))
        if self.workspace is not None and self.trace is None:
            try:
                trace = Path(self.session.end_profiling())
                self.trace = trace_summary(json.loads(trace.read_text()))
            finally:
                self.workspace.cleanup()
        return prediction, padding

    def detect(self, image, threshold=0.2, tiled=False, *, tight=False):
        regions = views(*image.size, tiled=tiled, tight=tight)
        proposals = []
        self.forward_ms = []
        for region in regions:
            prediction, padding = self._forward(image, region)
            for corners, score in self.decode(prediction, threshold):
                box = source_box(corners, padding, region)
                if box[2] > box[0] and box[3] > box[1]:
                    proposals.append(Proposal(box, score))
        return suppress(proposals)
