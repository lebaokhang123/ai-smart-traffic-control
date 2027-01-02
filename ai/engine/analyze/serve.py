"""Chạy AI Engine cho Backend: python -m ai.engine.analyze.serve"""
import argparse
import os
import sys
from pathlib import Path

from ..yolo_demo.detector import DEFAULT, SIZE, sha
from .regions import load_cameras


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="AI Engine v1.0: POST /v1/analyze")
    parser.add_argument("--onnx", type=Path, default=DEFAULT / "yolo11s_fp32_640.onnx")
    parser.add_argument("--cameras", type=Path, default=Path(__file__).with_name("cameras.json"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads phải là số dương")
    try:
        cameras = load_cameras(args.cameras)
    except (OSError, ValueError) as exc:
        sys.exit(f"Cấu hình camera không dùng được: {exc}")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      YOLO_CONFIG_DIR=str(DEFAULT / "ultralytics"), MPLCONFIGDIR=str(DEFAULT / "matplotlib"))
    import numpy as np
    import uvicorn

    from ..yolo_demo.detector import Detector
    from .service import create_app
    print("Đang nạp mô hình...", flush=True)
    try:
        detector = Detector(args.onnx.resolve(), args.threads)
        detector.infer(np.zeros((SIZE, SIZE, 3), dtype=np.uint8))  # lần chạy đầu luôn chậm
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        sys.exit(f"Không nạp được mô hình: {exc}")
    for (intersection, camera), config in cameras.items():
        print(f"{intersection}/{camera}: vùng {config['version']}, hướng {', '.join(config['directions'])}", flush=True)
    uvicorn.run(create_app(detector, cameras, f"{args.onnx.stem}@{sha(args.onnx)[:8]}"),
                host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
