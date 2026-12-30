"""Backend đèn giao thông thông minh. Chỉ dùng thư viện có sẵn của Python.

  python backend/server.py                              mô phỏng, chỉ mở trên máy này
  python backend/server.py --device http://192.168.4.1  điều khiển NodeMCU thật
  python backend/server.py --device auto                tự tìm NodeMCU trong mạng WiFi đang dùng
  python backend/server.py --lan                        cho điện thoại cùng mạng truy cập
  python backend/server.py --ai http://127.0.0.1:8001   gửi hình từ web sang AI Engine

Mã PIN người điều hành và khóa cho AI nằm trong backend/data/config.json (tự tạo lần đầu).
"""
import argparse
import csv
import hmac
import io
import json
import os
import re
import secrets
import socket
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from controller import ACTIONS, DEFAULT_GREEN, MAX_SET, MIN_SET, Controller

HERE = Path(__file__).resolve().parent
SESSION_SECONDS = 8 * 3600
MAX_CARS = 40
MAX_FRAME = 2 * 1024 * 1024  # theo AI_ENGINE.md
AI_FRESH = 3.0               # kết quả AI cũ hơn số giây này thì bỏ
AI_MAP = {"a": "north", "b": "east"}  # đường nào ứng với hướng nào của AI; đổi bằng "ai_map" trong config.json
ACTION_TEXT = {
    "A": "Giữ xanh đường A", "B": "Giữ xanh đường B", "RED": "Dừng cả hai đường",
    "NEXT": "Chuyển pha sớm", "RELEASE": "Trả về tự động",
}


class DeviceError(Exception):
    pass


class SimDevice:
    """Đèn ảo chạy trong bộ nhớ."""
    name = "Mô phỏng"

    def __init__(self):
        self.ctl, self.lock, self.last = Controller(), threading.Lock(), time.monotonic()

    def _advance(self):
        now = time.monotonic()
        dt, self.last = now - self.last, now
        while dt > 1e-6:
            self.ctl.step(min(0.1, dt))
            dt -= 0.1

    def state(self):
        with self.lock:
            self._advance()
            self.ctl.touch()
            return self.ctl.snapshot()

    def command(self, action):
        with self.lock:
            self._advance()
            return self.ctl.command(action)

    def count(self, a, b):
        with self.lock:
            self._advance()
            self.ctl.set_count(a, b)

    def timing(self, a, b):
        with self.lock:
            self._advance()
            self.ctl.set_timing(a, b)


def is_board(addr, port=80):
    """NodeMCU trả 401 kèm {"error":"key"} khi thiếu khóa, nên nhận ra được mà không phải gửi khóa đi."""
    try:
        with socket.create_connection((addr, port), timeout=1) as s:
            s.sendall(f"GET /state HTTP/1.0\r\nHost: {addr}\r\n\r\n".encode())
            reply = b""
            while len(reply) < 4096:  # đọc đủ là dừng: board trả lời ngay nhưng 2 giây sau mới đóng kết nối
                part = s.recv(1024)
                reply += part
                if b'"error"' in reply and b'"key"' in reply:
                    return b" 401 " in reply.split(b"\r\n", 1)[0]
                if not part:
                    break
        return False
    except OSError:
        return False


def find_board():
    """Dò NodeMCU trong mạng WiFi mà laptop đang dùng."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 9))  # chỉ để hỏi hệ điều hành dùng card mạng nào, không gửi gì
        mine = s.getsockname()[0]
    hosts = [f"{mine.rsplit('.', 1)[0]}.{i}" for i in range(1, 255)]
    with ThreadPoolExecutor(64) as pool:
        for addr, found in zip(hosts, pool.map(is_board, hosts)):
            if found:
                return addr
    raise OSError("không thấy NodeMCU")


class HttpDevice:
    """NodeMCU chạy iot/traffic_light_controller."""
    name = "NodeMCU"

    def __init__(self, url, key):
        self.auto = url == "auto"
        self.finding, self.searched = threading.Lock(), -60.0
        parts = urllib.parse.urlsplit(url)
        self.host, self.port, self.key = parts.hostname, parts.port or 80, key
        self.addr = None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _find(self):
        with self.finding:
            if self.addr:
                return self.addr
            if time.monotonic() - self.searched < 5:
                raise OSError("vừa dò xong")
            try:
                self.addr = find_board()
            finally:
                self.searched = time.monotonic()
            print(f"Tìm thấy NodeMCU ở {self.addr}", flush=True)
            return self.addr

    def _call(self, method, path, **query):
        addr = None
        try:
            addr = self.addr or (self._find() if self.auto else self.host)
            url = f"http://{addr}:{self.port}{path}" + ("?" + urllib.parse.urlencode(query) if query else "")
            req = urllib.request.Request(url, method=method, headers={"X-Key": self.key},
                                         data=b"" if method == "POST" else None)
            with self.opener.open(req, timeout=2) as res:
                return json.loads(res.read())
        except urllib.error.HTTPError as e:
            if e.code == 409:
                return None
            raise DeviceError(f"NodeMCU trả lỗi {e.code}") from e
        except (OSError, ValueError) as e:
            if self.auto and addr and self.addr == addr:
                self.addr = None  # IP có thể đã đổi, lần sau dò lại
            raise DeviceError("Không kết nối được NodeMCU") from e

    def state(self):
        return self._call("GET", "/state")

    def command(self, action):
        return self._call("POST", "/command", op=action) is not None

    def count(self, a, b):
        self._call("POST", "/count", a=a, b=b)

    def timing(self, a, b):
        self._call("POST", "/timing", a=a, b=b)


class AiError(Exception):
    pass


class AiClient:
    """Gọi POST /v1/analyze của AI Engine (AI_ENGINE.md v1.0)."""

    def __init__(self, url, mapping=AI_MAP):
        self.url, self.mapping = url.rstrip("/") + "/v1/analyze", mapping
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.busy = threading.Lock()
        self.stream, self.frame = None, 0

    def analyze(self, jpeg, stream):
        """Trả {"a": {...}, "b": {...}}. Gọi khi đang giữ self.busy."""
        if stream != self.stream:
            self.stream, self.frame = stream, 0
        self.frame += 1
        fields = {"intersection_id": "INT_01", "camera_id": "CAM_01", "stream_id": stream, "frame_id": self.frame,
                  "observed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")}
        mark = secrets.token_hex(16)
        body = "".join(f'--{mark}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in fields.items())
        body += f'--{mark}\r\nContent-Disposition: form-data; name="image"; filename="frame.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'
        req = urllib.request.Request(self.url, data=body.encode() + jpeg + f"\r\n--{mark}--\r\n".encode(),
                                     headers={"Content-Type": f"multipart/form-data; boundary={mark}"})
        start = time.monotonic()
        try:
            with self.opener.open(req, timeout=AI_FRESH) as res:
                data = json.loads(res.read())
            if time.monotonic() - start > AI_FRESH:
                raise AiError("AI trả lời quá chậm")
            if data["stream_id"] != stream or data["frame_id"] != self.frame:
                raise AiError("AI trả kết quả của khung hình khác")
            return {road: self._road(data["directions"][side]) for road, side in self.mapping.items()}
        except urllib.error.HTTPError as e:
            raise AiError(f"AI trả lỗi {e.code}") from e
        except OSError as e:
            raise AiError("Không kết nối được AI") from e
        except (ValueError, KeyError, TypeError) as e:
            raise AiError("AI trả dữ liệu sai định dạng") from e

    @staticmethod
    def _road(d):
        if d["status"] == "unavailable":
            return {"count": None, "ratio": None, "density": None}
        if d["status"] not in ("ok", "uncalibrated") or type(d["count"]) is not int or d["count"] < 0:
            raise ValueError("count")
        if d["density"] not in ("low", "medium", "high", None):
            raise ValueError("density")
        ratio = d["density_ratio"]
        return {"count": d["count"], "ratio": None if ratio is None else float(ratio), "density": d["density"]}


class Store:
    def __init__(self, path):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        with self.lock, self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS events(
                id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, source TEXT NOT NULL,
                message TEXT NOT NULL, road TEXT, seconds INTEGER, cars INTEGER)""")
            self.db.execute("CREATE TABLE IF NOT EXISTS timing(road TEXT PRIMARY KEY, seconds INTEGER NOT NULL)")

    def add(self, source, message, road=None, seconds=None, cars=None):
        with self.lock, self.db:
            self.db.execute("INSERT INTO events(ts,source,message,road,seconds,cars) VALUES(?,?,?,?,?,?)",
                            (int(time.time()), source, message, road, seconds, cars))

    def timing(self):
        with self.lock:
            return {"A": DEFAULT_GREEN, "B": DEFAULT_GREEN, **dict(self.db.execute("SELECT road,seconds FROM timing"))}

    def save_timing(self, timing):
        with self.lock, self.db:
            self.db.executemany("INSERT OR REPLACE INTO timing VALUES(?,?)", timing.items())

    def recent(self, limit):
        with self.lock:
            cur = self.db.execute("SELECT ts,source,message,road,seconds,cars FROM events ORDER BY id DESC LIMIT ?", (limit,))
            names = [c[0] for c in cur.description]
            return [dict(zip(names, row)) for row in cur]

    def close(self):
        with self.lock:
            self.db.close()


class App:
    def __init__(self, device, store, pin, ai_key, ai=None):
        self.device, self.store, self.pin, self.ai_key, self.ai = device, store, pin, ai_key, ai
        self.seen = None  # (thời điểm, kết quả AI mới nhất, lỗi)
        self.lock = threading.Lock()
        self.current, self.online = None, None
        self.timing = store.timing()
        self.timing_lock = threading.Lock()
        self.sessions = {}
        self.fails, self.locked_until = 0, 0.0
        self.release_sent = False
        self.stop = threading.Event()

    # --- Theo dõi thiết bị và ghi lịch sử ---
    def poll(self):
        try:
            new = self.device.state()
            with self.timing_lock:  # board vừa khởi động lại thì gửi lại số giây đã đặt
                if new["base"] != self.timing:
                    self.device.timing(self.timing["A"], self.timing["B"])
                    new = self.device.state()
        except DeviceError as e:
            with self.lock:
                changed, self.online = self.online is not False, False
            if changed:
                self.store.add("HE_THONG", str(e))
            return
        with self.lock:
            old, was_online = self.current, self.online
            self.current, self.online = new, True
            expired = bool(old and old["op"] and not new["op"] and not self.release_sent)
            if not new["op"]:
                self.release_sent = False
        if not was_online:
            self.store.add("HE_THONG", f"Đã kết nối: {self.device.name}")
        if expired:
            self.store.add("HE_THONG", "Đèn mất liên lạc với backend nên đã bỏ lệnh giữ")
        if not old or old["seq"] != new["seq"]:
            road = new["road"]
            human = new["source"] == "NGUOI"
            self.store.add(new["source"], f"Đường {road} xanh" + (" theo lệnh" if human else f" {new['plan']} giây"),
                           road, None if human else new["plan"], new["cars"][road] if new["source"] == "AI" else None)

    def run_poller(self):
        while not self.stop.wait(0.4):
            try:
                self.poll()
            except Exception as e:  # luồng nền không được chết vì một lần đọc lỗi
                print("Lỗi đọc thiết bị:", repr(e), file=sys.stderr)

    # --- Đăng nhập ---
    def login(self, pin):
        with self.lock:
            now = time.monotonic()
            if now < self.locked_until:
                return None, int(self.locked_until - now) + 1
            if not hmac.compare_digest(str(pin).encode(), self.pin.encode()):
                self.fails += 1
                if self.fails >= 5:
                    self.fails, self.locked_until = 0, now + 30
                return None, 0
            self.fails = 0
            self.sessions = {t: end for t, end in self.sessions.items() if end > now}
            token = secrets.token_urlsafe(32)
            self.sessions[token] = now + SESSION_SECONDS
            return token, 0

    def is_operator(self, token):
        with self.lock:
            return self.sessions.get(token, 0) > time.monotonic()

    def logout(self, token):
        with self.lock:
            self.sessions.pop(token, None)

    def set_timing(self, a, b):
        timing = {"A": a, "B": b}
        with self.timing_lock:
            self.device.timing(a, b)
            self.timing = timing
            self.store.save_timing(timing)
        self.store.add("NGUOI", f"Đặt đèn xanh: A {a} giây, B {b} giây")

    # --- Hình từ web sang AI ---
    def frame(self, jpeg, stream):
        """Trả trạng thái: off (chưa bật AI), busy (bỏ khung này), ok hoặc error."""
        if not self.ai:
            return "off"
        if not self.ai.busy.acquire(blocking=False):
            return "busy"
        try:
            roads, error = self.ai.analyze(jpeg, stream), None
        except AiError as e:
            roads, error = None, str(e)
        finally:
            self.ai.busy.release()
        with self.lock:
            self.seen = (time.monotonic(), roads, error)
        if error:
            return "error"
        a, b = roads["a"]["count"], roads["b"]["count"]
        if a is not None and b is not None:  # thiếu quan sát thì không gửi, không coi là 0 xe
            self.device.count(min(a, MAX_CARS), min(b, MAX_CARS))
        return "ok"

    def vision(self):
        if not self.ai:
            return {"status": "off"}
        with self.lock:
            seen = self.seen
        if not seen or time.monotonic() - seen[0] > AI_FRESH:
            return {"status": "idle"}
        return {"status": "error", "error": seen[2]} if seen[2] else {"status": "ok", **seen[1]}

    def command(self, action):
        if action == "RELEASE":
            with self.lock:
                self.release_sent = True
        ok = self.device.command(action)
        if ok:
            self.store.add("NGUOI", ACTION_TEXT[action])
        return ok


class Handler(BaseHTTPRequestHandler):
    server_version = "DenGiaoThong"
    app = None

    def log_message(self, *args):
        pass

    def send(self, code, body, kind="application/json; charset=utf-8", headers=()):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def fail(self, code, message):
        self.send(code, {"error": message})

    @property
    def token(self):
        try:
            c = SimpleCookie(self.headers.get("Cookie", "")).get("session")
        except CookieError:
            return ""
        return c.value if c else ""

    def raw(self, limit):
        try:
            size = int(self.headers.get("Content-Length", 0))
        except ValueError:
            size = -1
        if not 0 <= size <= limit:
            self.close_connection = True
            return None
        return self.rfile.read(size)

    def body(self):
        """JSON gửi lên, hoặc None nếu không hợp lệ."""
        raw = self.raw(4096)
        if raw is None or self.headers.get_content_type() != "application/json":
            return None
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        app = self.app
        if url.path == "/":
            return self.send(200, (HERE.parent / "dashboard" / "index.html").read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/state":
            with app.lock:
                light, online = app.current, app.online
            return self.send(200, {"online": bool(online), "device": app.device.name, "light": light,
                                   "operator": app.is_operator(self.token), "vision": app.vision()})
        if url.path == "/api/history":
            return self.send(200, {"events": app.store.recent(30)})
        if url.path == "/api/history.csv":
            out = io.StringIO()
            w = csv.writer(out)
            w.writerow(["thoi_gian", "nguon", "noi_dung", "duong", "giay_xanh", "so_xe"])
            for e in reversed(app.store.recent(100000)):
                stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["ts"]))
                w.writerow([stamp, e["source"], e["message"], e["road"], e["seconds"], e["cars"]])
            return self.send(200, out.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8",
                             [("Content-Disposition", 'attachment; filename="lich_su_den.csv"')])
        self.fail(404, "Không có đường dẫn này")

    def do_POST(self):
        app, path = self.app, urllib.parse.urlsplit(self.path).path
        if path == "/api/frame":
            return self.frame()
        data = self.body()
        if data is None:
            return self.fail(400, "Dữ liệu JSON không hợp lệ")
        try:
            if path == "/api/login":
                token, wait = app.login(data.get("pin", ""))
                if wait:
                    return self.fail(429, f"Sai quá nhiều lần, thử lại sau {wait} giây")
                if not token:
                    return self.fail(401, "Mã PIN không đúng")
                cookie = f"session={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={SESSION_SECONDS}"
                return self.send(200, {"ok": True}, headers=[("Set-Cookie", cookie)])
            if path == "/api/logout":
                app.logout(self.token)
                return self.send(200, {"ok": True}, headers=[("Set-Cookie", "session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0")])
            if path == "/api/command":
                if not app.is_operator(self.token):
                    return self.fail(401, "Cần đăng nhập người điều hành")
                action = data.get("action")
                if action not in ACTIONS:
                    return self.fail(400, "Lệnh không hợp lệ")
                if not app.command(action):
                    return self.fail(409, "Chỉ chuyển pha được khi đèn đang xanh ở chế độ tự động")
                return self.send(200, {"ok": True})
            if path == "/api/timing":
                if not app.is_operator(self.token):
                    return self.fail(401, "Cần đăng nhập người điều hành")
                a, b = data.get("a"), data.get("b")
                if not all(type(n) is int and MIN_SET <= n <= MAX_SET for n in (a, b)):
                    return self.fail(400, f"Số giây phải là số nguyên từ {MIN_SET} đến {MAX_SET}")
                app.set_timing(a, b)
                return self.send(200, {"ok": True})
            # Cổng chừa cho AI: {"a": 5, "b": 2}, gửi khoảng mỗi giây, kèm header X-AI-Key
            if path == "/api/ai/count":
                if not hmac.compare_digest(self.headers.get("X-AI-Key", "").encode(), app.ai_key.encode()):
                    return self.fail(401, "Sai khóa AI")
                a, b = data.get("a"), data.get("b")
                if not all(type(n) is int and 0 <= n <= MAX_CARS for n in (a, b)):
                    return self.fail(400, f"a và b phải là số nguyên từ 0 đến {MAX_CARS}")
                app.device.count(a, b)
                return self.send(200, {"ok": True})
        except DeviceError as e:
            return self.fail(503, str(e))
        self.fail(404, "Không có đường dẫn này")


    def frame(self):
        """Một khung hình JPEG từ web. Hình chỉ chuyển cho AI, không lưu lại."""
        app, jpeg = self.app, self.raw(MAX_FRAME)
        if jpeg is None:
            return self.fail(413, "Ảnh quá lớn, tối đa 2 MB")
        if not app.is_operator(self.token):
            return self.fail(401, "Cần đăng nhập người điều hành")
        stream = self.headers.get("X-Stream", "")
        if self.headers.get_content_type() != "image/jpeg" or not jpeg.startswith(b"\xff\xd8\xff"):
            return self.fail(415, "Chỉ nhận ảnh JPEG")
        if not re.fullmatch(r"[A-Za-z0-9-]{1,64}", stream):
            return self.fail(400, "Thiếu mã phiên X-Stream")
        try:
            self.send(200, {"ai": app.frame(jpeg, stream)})
        except DeviceError as e:
            self.fail(503, str(e))


def load_config(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    config = {"pin": f"{secrets.randbelow(10**6):06d}", "ai_key": secrets.token_urlsafe(18),
              "device_key": secrets.token_urlsafe(18)}
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


class Server(ThreadingHTTPServer):
    # Trên Windows, tùy chọn này cho phép hai chương trình mở cùng một cổng
    allow_reuse_address = os.name != "nt"


def make_server(app, host, port):
    handler = type("BoundHandler", (Handler,), {"app": app})
    return Server((host, port), handler)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Backend đèn giao thông thông minh")
    p.add_argument("--device", help="auto để tự tìm NodeMCU, hoặc địa chỉ như http://192.168.4.1; bỏ trống để mô phỏng")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--lan", action="store_true", help="cho thiết bị khác trong mạng truy cập")
    p.add_argument("--ai", help="địa chỉ AI Engine, ví dụ http://127.0.0.1:8001; bỏ trống nếu chưa có")
    args = p.parse_args()
    if args.device and args.device != "auto" and not urllib.parse.urlsplit(args.device).hostname:
        p.error("--device phải là auto hoặc có dạng http://192.168.4.1")

    data = HERE / "data"
    data.mkdir(exist_ok=True)
    config = load_config(data / "config.json")
    device = HttpDevice(args.device, config["device_key"]) if args.device else SimDevice()
    app = App(device, Store(data / "lich_su.db"), config["pin"], config["ai_key"],
              AiClient(args.ai, config.get("ai_map", AI_MAP)) if args.ai else None)
    try:
        server = make_server(app, "0.0.0.0" if args.lan else "127.0.0.1", args.port)
    except OSError as e:
        sys.exit(f"Không mở được cổng {args.port} ({e}). Hãy tắt backend đang chạy hoặc thêm --port 8001")
    threading.Thread(target=app.run_poller, daemon=True).start()
    print(f"Thiết bị: {device.name}\nAI: {args.ai or 'chưa bật'}\nMở: http://127.0.0.1:{args.port}\nMã PIN: xem {data / 'config.json'}\nNhấn Ctrl+C để dừng", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
