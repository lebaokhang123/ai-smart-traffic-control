"""POST /v1/analyze theo AI_ENGINE.md v1.0. Chưa có ByteTrack: mỗi ảnh được đếm độc lập."""
import io
import logging
import re
import time
from datetime import datetime
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException

from ..yolo_demo.detector import decode
from ..yolo_demo.service import LOOPBACK
from .regions import count_directions

MAX_IMAGE = 2 * 1024 * 1024
MAX_BODY = MAX_IMAGE + 64 * 1024  # phần dư cho các trường chữ của multipart
MAX_WIDTH, MAX_HEIGHT = 1920, 1080
TEXT_FIELDS = ("intersection_id", "camera_id", "stream_id", "frame_id", "observed_at")
UTC_TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z", re.ASCII)
log = logging.getLogger("uvicorn.error")


class ApiError(Exception):
    def __init__(self, status, code, message, retryable=False):
        super().__init__(message)
        self.status, self.code, self.message, self.retryable = status, code, message, retryable

    def response(self):
        return JSONResponse({"error": {"code": self.code, "message": self.message, "retryable": self.retryable}},
                            status_code=self.status)


def invalid(message):
    return ApiError(400, "INVALID_INPUT", message)


def unavailable(message):
    return ApiError(503, "ENGINE_UNAVAILABLE", message, retryable=True)


async def read_body(request):
    """Đọc hết dữ liệu trước khi trả lời; trả lời sớm thì Windows có thể ngắt kết nối, Backend không thấy mã lỗi."""
    length = request.headers.get("content-length", "")
    if not re.fullmatch(r"[0-9]{1,15}", length):
        raise invalid("Cần Content-Length.")
    if int(length) > MAX_BODY:
        raise ApiError(413, "IMAGE_TOO_LARGE", "Ảnh vượt giới hạn 2 MiB.")
    await request.body()  # Starlette giữ lại để request.form() đọc tiếp


async def read_form(request):
    """Trả (các trường chữ, ảnh JPEG)."""
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "multipart/form-data":
        raise invalid("Yêu cầu phải là multipart/form-data.")
    try:
        async with request.form(max_files=1, max_fields=16) as form:
            fields = {name: form.get(name) for name in TEXT_FIELDS}
            image = form.get("image")
            if not isinstance(image, UploadFile):
                raise invalid("Thiếu tệp image.")
            payload = await image.read()
    except HTTPException as exc:
        raise invalid("Không đọc được multipart.") from exc
    for name, value in fields.items():
        if not isinstance(value, str) or not 0 < len(value) <= 128:
            raise invalid(f"Thiếu hoặc sai trường {name}.")
    if not re.fullmatch(r"[1-9][0-9]{0,14}", fields["frame_id"]):
        raise invalid("frame_id phải là số nguyên dương.")
    try:
        if not UTC_TIME.fullmatch(fields["observed_at"]):
            raise ValueError
        datetime.fromisoformat(fields["observed_at"])
    except ValueError as exc:
        raise invalid("observed_at phải là giờ UTC RFC 3339 kết thúc bằng Z.") from exc
    return fields, payload


def read_image(payload):
    if len(payload) > MAX_IMAGE:
        raise ApiError(413, "IMAGE_TOO_LARGE", "Ảnh vượt giới hạn 2 MiB.")
    try:
        with Image.open(io.BytesIO(payload), formats=["JPEG"]) as probe:
            width, height = probe.size
    except (OSError, Image.DecompressionBombError) as exc:
        raise ApiError(415, "INVALID_IMAGE", "Ảnh phải là JPEG hợp lệ.") from exc
    if width > MAX_WIDTH or height > MAX_HEIGHT:
        raise ApiError(413, "IMAGE_TOO_LARGE", f"Ảnh tối đa {MAX_WIDTH} × {MAX_HEIGHT}.")
    try:
        return decode(payload)
    except ValueError as exc:
        raise ApiError(415, "INVALID_IMAGE", str(exc)) from exc


class Engine:
    def __init__(self, detector, cameras, model_version):
        self.detector, self.cameras, self.model_version = detector, cameras, model_version
        self.busy = {key: Lock() for key in cameras}  # mỗi camera chỉ một yêu cầu đang xử lý
        self.cpu = Lock()                             # các camera lần lượt dùng chung CPU
        self.latest = {}                              # camera -> (stream_id, frame_id) gần nhất

    def analyze(self, fields, payload, start):
        key = fields["intersection_id"], fields["camera_id"]
        camera = self.cameras.get(key)
        if camera is None:
            raise ApiError(404, "UNKNOWN_CAMERA", "Chưa có cấu hình camera.")
        if not self.busy[key].acquire(blocking=False):
            raise unavailable("Camera này đang có ảnh được xử lý.")
        try:
            return self._analyze(key, camera, fields, payload, start)
        finally:
            self.busy[key].release()

    def _analyze(self, key, camera, fields, payload, start):
        stream, frame = fields["stream_id"], int(fields["frame_id"])
        # Chỉ nhớ phiên hiện hành; phiên khác được coi là vừa mở lại.
        last_stream, last_frame = self.latest.get(key, (None, 0))
        if stream == last_stream and frame <= last_frame:
            raise ApiError(409, "OUT_OF_ORDER", "Khung hình trùng hoặc cũ hơn khung đã xử lý.")
        image = read_image(payload)
        height, width = image.shape[:2]
        try:
            with self.cpu:
                detections, _ = self.detector.infer(image)
        except Exception as exc:
            log.exception("Mô hình không xử lý được khung hình")
            raise unavailable("Mô hình không trả được kết quả.") from exc
        self.latest[key] = stream, frame
        boxes = [d["xyxy"] for d in detections if d["xyxy"][2] > d["xyxy"][0] and d["xyxy"][3] > d["xyxy"][1]]
        return {"schema_version": "1.0", **fields, "frame_id": frame,
                "model_version": self.model_version, "roi_version": camera["version"],
                "processing_ms": round((time.perf_counter() - start) * 1000, 1),
                "directions": count_directions(boxes, width, height, camera["directions"])}


def create_app(detector, cameras, model_version):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    engine = Engine(detector, cameras, model_version)

    @app.exception_handler(ApiError)
    async def api_error(request, exc):
        return exc.response()

    @app.post("/v1/analyze")
    async def analyze(request: Request):
        start = time.perf_counter()
        await read_body(request)
        # Chỉ Backend cùng máy được gọi; trang web lạ trong trình duyệt thì không.
        if not LOOPBACK.fullmatch(request.headers.get("host", "")) or "origin" in request.headers:
            return JSONResponse({"error": {"code": "FORBIDDEN", "message": "Chỉ nhận yêu cầu từ Backend cùng máy.",
                                           "retryable": False}}, status_code=403)
        fields, payload = await read_form(request)
        return await run_in_threadpool(engine.analyze, fields, payload, start)

    return app
