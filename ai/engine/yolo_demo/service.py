"""Loopback endpoints for the YOLO11-S QA browser."""
import hashlib
import re
import time
from pathlib import Path
from threading import Lock

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from .detector import CLASSES, CONF, SIZE, SOURCE_SHA, Detector, decode, sha

HERE = Path(__file__).resolve().parent
MAX_BODY = 20 * 1024 * 1024
LOOPBACK = re.compile(r"(?:127\.0\.0\.1|localhost)(?::\d+)?\Z")


def error(status, detail):
    return JSONResponse({"error": detail}, status_code=status)


def create_app(model_path, threads, *, comparison=None, frontend=HERE):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    detector, model_hash, version = None, None, None
    if comparison is not None:
        reason = None
    elif model_path.is_file():
        try:
            import onnxruntime
            candidate = Detector(model_path, threads)
            # Load the lazy CPU operators before accepting any user observation.
            candidate.infer(np.zeros((SIZE, SIZE, 3), dtype=np.uint8))
            detector = candidate
            model_hash, version = sha(model_path), onnxruntime.__version__
            reason = None
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
            reason = f"Không nạp được ONNX đã xác minh: {exc}"
    else:
        reason = "Chưa có ONNX đã xác minh. Chạy lệnh export sau khi có checkpoint đúng SHA."
    busy = Lock()

    @app.middleware("http")
    async def local_only(request, call_next):
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if not LOOPBACK.fullmatch(host) or (origin and origin != f"http://{host}"):
            return error(403, "Chỉ cho phép giao diện loopback cùng origin.")
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src 'self' blob:; media-src blob:; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.get("/")
    def index():
        return FileResponse(frontend / "index.html", media_type="text/html")

    @app.get("/viewer.js")
    def javascript():
        return FileResponse(frontend / "viewer.js", media_type="text/javascript")

    @app.get("/viewer.css")
    def css():
        return FileResponse(HERE / "viewer.css", media_type="text/css")

    if comparison is not None:
        @app.get("/compare.css")
        def comparison_css():
            return FileResponse(frontend / "compare.css", media_type="text/css")

    @app.get("/api/status")
    def status():
        return dict(ready=detector is not None, reason=reason, checkpoint_sha256=SOURCE_SHA,
                    onnx_sha256=model_hash, onnxruntime=version, threads=threads,
                    provider="CPUExecutionProvider" if detector else None, classes=CLASSES, confidence=CONF)

    if comparison is not None:
        @app.get("/api/models")
        def models():
            return {key: value[1] for key, value in comparison.items()}

    def process(active_detector, payload, frame, start):
        decoded = decode(payload)
        detections, detector_ms = active_detector.infer(decoded)
        detections = [d for d in detections if d["xyxy"][2] > d["xyxy"][0] and d["xyxy"][3] > d["xyxy"][1]]
        height, width = decoded.shape[:2]
        counts = dict.fromkeys(CLASSES, 0)
        for item in detections:
            counts[item["label"]] += 1
        return dict(frame_id=frame, width=width, height=height, detections=detections,
                    counts=counts, count=len(detections), detector_ms=detector_ms,
                    processing_ms=(time.perf_counter() - start) * 1000)

    @app.post("/api/detect")
    async def detect(request: Request):
        start = time.perf_counter()
        active_detector, model_info = detector, None
        if comparison is not None:
            model_id = request.headers.get("x-model-id", "")
            if model_id not in comparison:
                return error(400, "Chọn một mô hình hợp lệ.")
            active_detector, model_info = comparison[model_id]
        if active_detector is None:
            return error(503, model_info["reason"] if model_info else reason)
        if request.headers.get("content-type", "").split(";")[0] not in {"image/png", "image/jpeg"}:
            return error(415, "Mỗi yêu cầu chỉ nhận một frame JPEG/PNG.")
        frame = request.headers.get("x-frame-id", "")
        if not re.fullmatch(r"[1-9]\d{0,14}", frame):
            return error(400, "Thiếu frame_id hợp lệ.")
        if not busy.acquire(blocking=False):
            return error(429, "CPU đang xử lý một frame.")
        try:
            payload = bytearray()
            async for chunk in request.stream():
                if len(payload) + len(chunk) > MAX_BODY:
                    return error(413, "Frame vượt giới hạn 20 MiB.")
                payload.extend(chunk)
            result = await run_in_threadpool(process, active_detector, payload, int(frame), start)
            if model_info is not None:
                result.update(model_id=model_id, onnx_sha256=model_info["onnx_sha256"],
                              manifest_sha256=model_info["manifest_sha256"], input_sha256=hashlib.sha256(payload).hexdigest())
            return result
        except ValueError as exc:
            return error(400, str(exc))
        except RuntimeError:
            return error(503, "ONNX không trả được quan sát hợp lệ.")
        finally:
            busy.release()

    return app
