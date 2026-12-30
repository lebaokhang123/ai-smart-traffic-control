"""Local inference-only entry point for the verified YOLO11-S viewer."""
import argparse
import os
from pathlib import Path

from .detector import DEFAULT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=DEFAULT / "yolo11s_fp32_640.onnx")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    DEFAULT.mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      YOLO_CONFIG_DIR=str(DEFAULT / "ultralytics"),
                      MPLCONFIGDIR=str(DEFAULT / "matplotlib"))
    import uvicorn
    from .service import create_app
    uvicorn.run(create_app(args.onnx.resolve(), args.threads), host="127.0.0.1",
                port=args.port, access_log=False)


if __name__ == "__main__":
    main()
