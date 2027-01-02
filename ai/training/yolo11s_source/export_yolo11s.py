"""Source of the verified static ONNX export; no retraining or export is run automatically."""
import json
import shutil
import tempfile
from pathlib import Path
from ai.engine.yolo_demo.detector import (CLASSES, COCO_CONF, CONF, IOU, MAX_DET, SIZE,
    SOURCE_SHA, ULTRA_VERSION, Detector, sha, trusted_model, verify_source)
def export(source, output):
    import onnx

    verify_source(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = output.with_suffix(".manifest.json")
    if output.exists() or manifest.exists():
        if output.is_file() and manifest.is_file() and json.loads(manifest.read_bytes())["onnx_sha256"] == sha(output):
            Detector(output)
            print(f"ONNX đã xác minh: {output}")
            return
        raise FileExistsError("Giữ nguyên artifact ONNX hiện có. Chọn đường dẫn khác nếu cần xuất lại.")
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        checkpoint = Path(work) / source.name
        shutil.copyfile(source, checkpoint)
        exported = Path(trusted_model(checkpoint).export(
            format="onnx", imgsz=SIZE, batch=1, dynamic=False, half=False,
            simplify=False, nms=False, opset=18, device="cpu",
        ))
        onnx.checker.check_model(str(exported))
        graph = onnx.load(str(exported), load_external_data=False)
        opset = next(entry.version for entry in graph.opset_import if entry.domain == "")
        if opset != 18:
            raise ValueError(f"Expected ONNX opset 18, got {opset}.")
        if any(initializer.data_location == onnx.TensorProto.EXTERNAL for initializer in graph.graph.initializer):
            raise ValueError("Expected a self-contained ONNX model.")
        provenance = dict(source_sha256=SOURCE_SHA, onnx_sha256=sha(exported), classes=CLASSES,
                          ultra=ULTRA_VERSION, input=[1, 3, SIZE, SIZE], output=[1, 8, 8400],
                          dtype="float32", opset=opset, provider="CPUExecutionProvider",
                          conf=CONF, coco_conf=COCO_CONF, nms_iou=IOU, max_det=MAX_DET,
                          letterbox="static 640x640, auto=False, pad=114, centered, RGB/255")
        receipt = exported.with_suffix(".manifest.json")
        receipt.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        Detector(exported)
        with output.open("xb") as destination, exported.open("rb") as stream:
            shutil.copyfileobj(stream, destination)
        with manifest.open("x", encoding="utf-8") as destination:
            destination.write(receipt.read_text(encoding="utf-8"))
    print(f"{output}\nSHA-256 {provenance['onnx_sha256']}")
