"""Kiểm thử /v1/analyze qua HTTP thật, dùng bộ nhận diện giả nên không cần file ONNX.

python -m unittest discover -s ai/engine/tests
"""
import io
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ai.engine.analyze.regions import UNAVAILABLE, count_directions, load_cameras
from ai.engine.analyze.service import create_app

LEFT = [[0, 0], [.5, 0], [.5, 1], [0, 1]]
RIGHT = [[.5, 0], [1, 0], [1, 1], [.5, 1]]


def box(x, y):
    """Khung xe có trung điểm cạnh đáy tại (x, y), ảnh 100 × 100."""
    return [x - 2, y - 5, x + 2, y]


class RegionTest(unittest.TestCase):
    def test_density_thresholds(self):
        for count, ratio, level in ((0, 0, "low"), (3, .3, "medium"), (7, .7, "high"), (12, 1, "high")):
            got = count_directions([box(20, 50)] * count, 100, 100, {"north": {"polygon": LEFT, "capacity": 10}})
            self.assertEqual(got["north"], {"status": "ok", "count": count, "capacity": 10,
                                            "density_ratio": ratio, "density": level})
            self.assertEqual(got["west"], UNAVAILABLE)

    def test_each_car_counted_once(self):
        regions = {"east": {"polygon": RIGHT}, "north": {"polygon": LEFT}}
        got = count_directions([box(50, 50), box(10, 100), box(90, 10)], 100, 100, regions)
        self.assertEqual((got["north"]["count"], got["east"]["count"]), (2, 1))  # xe trên biên chung thuộc north
        self.assertEqual((got["north"]["status"], got["north"]["density"]), ("uncalibrated", None))

    def test_outside_and_bottom_edge(self):
        small = {"north": {"polygon": [[.4, .4], [.6, .4], [.5, .8]]}}
        # Khung lớn phủ vùng nhưng đáy nằm ngoài thì không tính
        self.assertEqual(count_directions([[30, 10, 70, 95]], 100, 100, small)["north"]["count"], 0)
        self.assertEqual(count_directions([box(50, 60)], 100, 100, small)["north"]["count"], 1)

    def test_config(self):
        for name in ("cameras.json", "cameras.demo-clip.json"):
            load_cameras(Path(__file__).resolve().parents[1] / "analyze" / name)
        good = {"intersection_id": "I", "camera_id": "C", "version": "v", "directions": {"north": {"polygon": LEFT}}}
        bad = [{"cameras": []}, {}, {"cameras": [good, good]}, {"cameras": [{**good, "directions": {}}]}]
        for region in ({"polygon": LEFT[:2]}, {"polygon": [[0, 0], [2, 0], [1, 1]]}, {"polygon": LEFT, "capacity": 0}, {}):
            bad.append({"cameras": [{**good, "directions": {"north": region}}]})
        bad.append({"cameras": [{**good, "directions": {"up": {"polygon": LEFT}}}]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            for data in bad:
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError, msg=data):
                    load_cameras(path)


class FakeDetector:
    def __init__(self):
        self.boxes, self.fail = [], False
        self.entered, self.release = threading.Event(), threading.Event()
        self.release.set()

    def infer(self, image):
        self.entered.set()
        self.release.wait(5)
        if self.fail:
            raise RuntimeError("hỏng")
        return [{"xyxy": b} for b in self.boxes], 1.0


def jpeg(width=100, height=100, kind="JPEG"):
    out = io.BytesIO()
    Image.new("RGB", (width, height)).save(out, kind)
    return out.getvalue()


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.detector = FakeDetector()
        regions = {"north": {"polygon": LEFT, "capacity": 10}, "east": {"polygon": RIGHT}}
        cameras = {("INT_01", c): {"version": "r1", "directions": regions} for c in ("CAM_01", "CAM_02")}
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(create_app(self.detector, cameras, "m1"), log_level="critical"))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [sock]}, daemon=True)
        self.thread.start()
        while not self.server.started:
            time.sleep(.01)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def tearDown(self):
        self.detector.release.set()
        self.server.should_exit = True
        self.thread.join(5)

    def post(self, image=None, headers=None, **changes):
        fields = {"intersection_id": "INT_01", "camera_id": "CAM_01", "stream_id": "s1", "frame_id": 1,
                  "observed_at": "2026-12-29T08:00:00.123456Z", **changes}
        body = b"".join(f'--x\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                        for k, v in fields.items() if v is not None)
        if image != b"":
            body += (b'--x\r\nContent-Disposition: form-data; name="image"; filename="f.jpg"\r\n'
                     b"Content-Type: image/jpeg\r\n\r\n" + (image or jpeg()) + b"\r\n")
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/analyze", body + b"--x--\r\n",
                                         {"Content-Type": "multipart/form-data; boundary=x", **(headers or {})})
        try:
            with self.opener.open(request, timeout=10) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            error = json.loads(exc.read())["error"]
            self.assertEqual(error["retryable"], exc.code == 503)
            return exc.code, error["code"]

    def test_success_matches_contract(self):
        self.detector.boxes = [box(20, 50)] * 8 + [box(80, 50)] * 2 + [[5, 5, 5, 9]]  # khung cuối bị suy biến
        status, data = self.post()
        self.assertEqual(status, 200)
        self.assertGreaterEqual(data.pop("processing_ms"), 0)
        self.assertEqual(data, {
            "schema_version": "1.0", "intersection_id": "INT_01", "camera_id": "CAM_01", "stream_id": "s1",
            "frame_id": 1, "observed_at": "2026-12-29T08:00:00.123456Z", "model_version": "m1", "roi_version": "r1",
            "directions": {
                "north": {"status": "ok", "count": 8, "capacity": 10, "density_ratio": .8, "density": "high"},
                "east": {"status": "uncalibrated", "count": 2, "capacity": None, "density_ratio": None, "density": None},
                "south": UNAVAILABLE, "west": UNAVAILABLE}})

    def test_order_per_stream_and_camera(self):
        self.assertEqual(self.post(frame_id=5)[0], 200)
        for old in (5, 4):
            self.assertEqual(self.post(frame_id=old), (409, "OUT_OF_ORDER"))
        self.assertEqual(self.post(camera_id="CAM_02", frame_id=5)[0], 200)
        self.assertEqual(self.post(frame_id=9)[0], 200)  # được phép nhảy số
        self.assertEqual(self.post(stream_id="s2")[0], 200)

    def test_invalid_input(self):
        for changes in ({"frame_id": 0}, {"frame_id": "1.5"}, {"frame_id": None}, {"stream_id": ""},
                        {"observed_at": "2026-12-29T08:00:00+07:00"}, {"observed_at": "2026-13-29T08:00:00Z"},
                        {"image": b""}, {"headers": {"Content-Type": "application/json"}}):
            self.assertEqual(self.post(**changes), (400, "INVALID_INPUT"), changes)
        self.assertEqual(self.post(camera_id="CAM_99"), (404, "UNKNOWN_CAMERA"))
        for headers in ({"Origin": "http://la.example"}, {"Host": "la.example"}):
            self.assertEqual(self.post(headers=headers), (403, "FORBIDDEN"))

    def test_rejection_reads_whole_body(self):
        big = jpeg() + b"0" * 1_500_000
        for _ in range(20):  # trả lời khi chưa đọc hết thì khoảng 4/10 lần bị ngắt kết nối trên Windows
            self.assertEqual(self.post(big, {"Origin": "http://la.example"}), (403, "FORBIDDEN"))

    def test_bad_images(self):
        for image in (jpeg(kind="PNG"), b"khong phai anh", jpeg()[:200]):
            self.assertEqual(self.post(image), (415, "INVALID_IMAGE"))
        for image in (jpeg(1921, 10), jpeg(10, 1081), jpeg() + b"0" * 2 * 1024 * 1024):
            self.assertEqual(self.post(image), (413, "IMAGE_TOO_LARGE"))
        self.assertEqual(self.post()[0], 200)  # ảnh hỏng không chiếm mất frame_id

    def test_model_failure_then_recovery(self):
        self.detector.fail = True
        with self.assertLogs("uvicorn.error", "ERROR"):
            self.assertEqual(self.post(), (503, "ENGINE_UNAVAILABLE"))
        self.detector.fail = False
        self.assertEqual(self.post()[0], 200)

    def test_busy_camera(self):
        self.detector.release.clear()
        first = []
        thread = threading.Thread(target=lambda: first.append(self.post()))
        thread.start()
        self.assertTrue(self.detector.entered.wait(5))
        self.assertEqual(self.post(frame_id=2), (503, "ENGINE_UNAVAILABLE"))
        self.detector.release.set()
        thread.join(5)
        self.assertEqual(first[0][0], 200)


if __name__ == "__main__":
    unittest.main()
