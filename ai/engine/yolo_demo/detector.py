"""Verified static YOLO11-S CPU inference for the local QA viewer."""
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np

SOURCE_SHA = "2380c320135dec4ce592c0bdac859e03c5c65df8923223cdeb23a54767532fd6"
CLASSES = ("motorcycle", "car", "bus", "truck")
SIZE, MAX_DET = 640, 300
CONF, IOU = .25, .70
COCO_CONF = .001
ULTRA_VERSION = "8.3.120"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "ai/benchmark/outputs/yolo11s_demo"
PINNED_VAL = "f8c3a46679374fab75d2b23e3c52e197e7be04ffc193352eb7d37550b2313c51"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_source(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluated checkpoint: {path}")
    if sha(path) != SOURCE_SHA:
        raise ValueError(f"Checkpoint SHA-256 differs from the evaluated YOLO11-S FP32 artifact: {path}")


def trusted_model(path):
    verify_source(path)
    import torch
    import ultralytics

    if ultralytics.__version__ != ULTRA_VERSION:
        raise ValueError(f"Requires Ultralytics {ULTRA_VERSION}; found {ultralytics.__version__}")
    model = ultralytics.YOLO(str(path))
    if [model.names[i] for i in range(len(model.names))] != list(CLASSES):
        raise ValueError(f"Unexpected checkpoint class order: {model.names}")
    for name, tensor in model.model.state_dict().items():
        if tensor.is_floating_point() and (tensor.dtype != torch.float32 or not torch.isfinite(tensor).all().item()):
            raise ValueError(f"Nonfinite or non-FP32 checkpoint tensor: {name}")
    return model


def decode(payload):
    import cv2
    from PIL import Image

    try:
        with Image.open(io.BytesIO(payload)) as probe:
            kind, (width, height) = probe.format, probe.size
        if kind not in ("JPEG", "PNG") or width * height > 16_000_000:
            raise ValueError("Chỉ nhận JPEG/PNG tối đa 16 megapixel.")
        decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None or not decoded.size:
            raise ValueError("Không giải mã được ảnh.")
        return decoded
    except (OSError, Image.DecompressionBombError, cv2.error) as exc:
        raise ValueError("Không giải mã được ảnh JPEG/PNG hợp lệ.") from exc


class Detector:
    def __init__(self, path, threads=4):
        import onnxruntime as ort
        import torch
        import ultralytics
        from ultralytics.data.augment import LetterBox
        from ultralytics.utils import ops

        if ultralytics.__version__ != ULTRA_VERSION:
            raise ValueError(f"Requires Ultralytics {ULTRA_VERSION}")
        manifest = json.loads(path.with_suffix(".manifest.json").read_bytes())
        if manifest["source_sha256"] != SOURCE_SHA or manifest["onnx_sha256"] != sha(path) or manifest["classes"] != list(CLASSES):
            raise ValueError("ONNX manifest does not match the approved SHA and class order.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        inp, = self.session.get_inputs()
        out, = self.session.get_outputs()
        if (self.session.get_providers() != ["CPUExecutionProvider"] or inp.shape != [1, 3, SIZE, SIZE]
            or inp.type != "tensor(float)" or out.shape != [1, 8, 8400] or out.type != "tensor(float)"):
            raise ValueError("Unexpected static YOLO11 ONNX tensor signature or provider.")
        self.input, self.output = inp.name, out.name
        self.letterbox = LetterBox((SIZE, SIZE), auto=False)
        torch.set_num_threads(threads)
        self.torch, self.ops = torch, ops

    def infer(self, image, confidence=CONF):
        resized = self.letterbox(image=image)
        tensor = np.ascontiguousarray(resized[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        tensor /= np.float32(255)
        start = time.perf_counter()
        raw, = self.session.run([self.output], {self.input: tensor})
        detector_ms = (time.perf_counter() - start) * 1000
        if not np.isfinite(raw).all():
            raise RuntimeError("ONNX trả tensor không hữu hạn.")
        selected, = self.ops.non_max_suppression(self.torch.from_numpy(raw), confidence, IOU,
                                                nc=len(CLASSES), max_det=MAX_DET)
        if len(selected):
            self.ops.scale_boxes((SIZE, SIZE), selected[:, :4], image.shape[:2])
        boxes = [dict(xyxy=row[:4], score=row[4], class_id=int(row[5]), label=CLASSES[int(row[5])])
                 for row in selected.tolist()]
        return boxes, detector_ms
