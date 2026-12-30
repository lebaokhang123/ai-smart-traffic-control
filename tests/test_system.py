"""Chạy từ thư mục gốc: python tests/test_system.py"""
import email
import json
import random
import socket
import sys
import tempfile
import threading
import unittest
import unittest.mock
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from controller import Controller
import server
from server import AiClient, App, DeviceError, HttpDevice, SimDevice, Store, make_server

LIT = {"GREEN": 2, "YELLOW": 1, "RED": 0}


def lamps(c):
    return {r: LIT[c.state] if c.road == r else 0 for r in "AB"}


class ControllerTest(unittest.TestCase):
    def test_random_commands_never_skip_yellow(self):
        rnd = random.Random(4)
        greens = 0
        for _ in range(10):
            c, t, prev, yellow, red = Controller(), 0.0, None, None, None
            prev = lamps(c)
            for _ in range(36000):
                x = rnd.random()
                if x < .01:
                    c.set_count(rnd.randrange(16), rnd.randrange(16))
                elif x < .02:
                    c.command(rnd.choice(["A", "B", "RED", "NEXT", "RELEASE"]))
                elif x < .022:
                    c.set_timing(rnd.randrange(5, 60), rnd.randrange(5, 60))
                c.touch()
                c.step(.1)
                t += .1
                now = lamps(c)
                self.assertIn(0, now.values())
                for r in "AB":
                    if prev[r] == 2 and now[r] != 2:
                        self.assertEqual(now[r], 1)
                        yellow = t
                    if prev[r] == 1 and now[r] != 1:
                        self.assertEqual(now[r], 0)
                        self.assertGreater(t - yellow, 2.85)
                        red = t
                    if prev[r] != 2 and now[r] == 2:
                        self.assertGreater(t - red, .85)
                        greens += 1
                prev = now
        self.assertGreater(greens, 500)

    def test_green_time(self):
        c = Controller()
        self.assertEqual(c.green_time("A"), 12)
        c.set_count(3, 1)
        self.assertEqual(c.green_time("A"), 18)
        c.set_count(8, 0)
        self.assertEqual(c.green_time("A"), 30)
        c.set_count(0, 20)
        self.assertEqual(c.green_time("A"), 8)
        c.step(5.5)
        self.assertEqual(c.green_time("A"), 12)

    def test_hold_stays_until_release_or_lost_contact(self):
        for action, state in (("B", "GREEN"), ("RED", "RED")):
            c = Controller()
            c.command(action)
            for _ in range(6000):
                c.touch()
                c.step(.1)
            self.assertEqual((c.state, c.op), (state, action))
            for _ in range(102):
                c.step(.1)
            self.assertIsNone(c.op)

    def test_custom_seconds(self):
        c = Controller()
        c.step(4)
        c.set_timing(40, 6)
        self.assertEqual((c.plan, c.left), (40, 36))
        for _ in range(362 + 40):
            c.step(.1)
        self.assertEqual((c.road, c.state, c.plan), ("B", "GREEN", 6))
        c.set_count(5, 0)
        self.assertEqual((c.green_time("A"), c.green_time("B")), (40, 6))
        c.set_count(0, 8)
        self.assertEqual((c.green_time("A"), c.green_time("B")), (36, 30))


class FakeNodeMcu(BaseHTTPRequestHandler):
    """Giả lập đúng các đường dẫn của iot/traffic_light_controller."""
    ctl = None

    def log_message(self, *a):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_any(self):
        url = urllib.parse.urlsplit(self.path)
        q = dict(urllib.parse.parse_qsl(url.query))
        if self.headers.get("X-Key") != "khoa":
            return self.reply(401, {"error": "key"})
        if url.path == "/command" and not self.ctl.command(q["op"]):
            return self.reply(409, {})
        if url.path == "/count":
            self.ctl.set_count(int(q["a"]), int(q["b"]))
        if url.path == "/timing":
            self.ctl.set_timing(int(q["a"]), int(q["b"]))
        self.ctl.touch()
        self.reply(200, self.ctl.snapshot())

    do_GET = do_POST = handle_any


class FakeAi(BaseHTTPRequestHandler):
    """Trả lời theo AI_ENGINE.md v1.0; reply là dict các hướng, hoặc mã lỗi HTTP."""
    reply, seen = None, None

    def log_message(self, *a):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        msg = email.message_from_bytes(b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + raw)
        part = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True) for p in msg.get_payload()}
        self.seen.append(part)
        if isinstance(self.reply["value"], int):
            self.send_response(self.reply["value"])
            return self.end_headers()
        data = json.dumps({"stream_id": part["stream_id"].decode(), "frame_id": int(part["frame_id"]),
                           "directions": self.reply["value"]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data)


def side(count, ratio=None, density=None, status="ok"):
    return {"status": status, "count": count, "capacity": None, "density_ratio": ratio, "density": density}


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.start(SimDevice())

    def start(self, device):
        self.store = Store(Path(self.tmp.name) / f"{id(device)}.db")
        self.app = App(device, self.store, "123456", "khoa-ai")
        self.server = make_server(self.app, "127.0.0.1", 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.cookie = ""
        self.app.poll()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.store.close()
        self.tmp.cleanup()

    def call(self, path, body=None, kind="application/json", **headers):
        headers = {k.replace("_", "-"): v for k, v in headers.items()}
        if self.cookie:
            headers["Cookie"] = self.cookie
        if body is not None:
            headers["Content-Type"] = kind
        req = urllib.request.Request(f"http://127.0.0.1:{self.server.server_port}{path}", headers=headers,
                                     data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                raw, code, res = r.read(), r.status, r.headers
        except urllib.error.HTTPError as e:
            raw, code, res = e.read(), e.code, e.headers
        if res.get("Set-Cookie"):
            self.cookie = res["Set-Cookie"].split(";")[0]
        return code, json.loads(raw) if "json" in res["Content-Type"] else raw.decode("utf-8-sig")

    def frame(self, data=b"\xff\xd8\xff-anh", kind="image/jpeg", stream="s1"):
        req = urllib.request.Request(f"http://127.0.0.1:{self.server.server_port}/api/frame", data=data,
                                     headers={"Content-Type": kind, "X-Stream": stream, "Cookie": self.cookie})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read()).get("ai")
        except urllib.error.HTTPError as e:
            return e.code, None

    def test_frame_goes_to_ai_and_counts_reach_lights(self):
        self.assertEqual(self.frame()[0], 401)
        self.login()
        self.assertEqual(self.frame(), (200, "off"))
        self.assertEqual(self.call("/api/state")[1]["vision"], {"status": "off"})
        reply, seen = {}, []
        ai = ThreadingHTTPServer(("127.0.0.1", 0), type("Ai", (FakeAi,), {"reply": reply, "seen": seen}))
        threading.Thread(target=ai.serve_forever, daemon=True).start()
        self.app.ai = AiClient(f"http://127.0.0.1:{ai.server_port}")
        off = side(None, status="unavailable")
        cars = lambda: self.app.device.state()["cars"]

        reply["value"] = {"north": side(8, .8, "high"), "east": side(2, .25, "low"), "south": off, "west": off}
        self.assertEqual(self.frame(), (200, "ok"))
        self.assertEqual(cars(), {"A": 8, "B": 2})
        vision = self.call("/api/state")[1]["vision"]
        self.assertEqual((vision["status"], vision["a"]["density"], vision["b"]["count"]), ("ok", "high", 2))
        self.assertEqual(seen[0]["image"], b"\xff\xd8\xff-anh")
        self.assertTrue(seen[0]["observed_at"].endswith(b"Z"))

        reply["value"] = {"north": side(55, status="uncalibrated"), "east": side(3), "south": off, "west": off}
        self.assertEqual(self.frame(), (200, "ok"))
        self.assertEqual(cars(), {"A": 40, "B": 3})
        reply["value"] = {"north": off, "east": side(9), "south": off, "west": off}
        self.assertEqual(self.frame(), (200, "ok"))
        self.assertEqual(cars(), {"A": 40, "B": 3})  # thiếu một hướng thì giữ nguyên, không ghi 0
        for bad in (503, {"north": side(-1), "east": side(1)}, {"north": side(1)}):
            reply["value"] = bad
            self.assertEqual(self.frame(stream="s2"), (200, "error"))
        self.assertEqual([p["frame_id"] for p in seen], [b"1", b"2", b"3", b"1", b"2", b"3"])
        self.assertEqual(self.call("/api/state")[1]["vision"]["status"], "error")

        with self.app.ai.busy:
            self.assertEqual(self.frame(), (200, "busy"))
        self.assertEqual(self.frame(kind="text/plain")[0], 415)
        self.assertEqual(self.frame(data=b"<html>")[0], 415)
        self.assertEqual(self.frame(stream="a b")[0], 400)
        ai.shutdown()
        ai.server_close()
        self.assertEqual(self.frame(), (200, "error"))

    def login(self):
        self.assertEqual(self.call("/api/login", {"pin": "123456"})[0], 200)

    def test_operator_flow(self):
        self.assertEqual(self.call("/api/command", {"action": "B"})[0], 401)
        self.assertEqual(self.call("/api/login", {"pin": "sai"})[0], 401)
        self.login()
        self.assertTrue(self.call("/api/state")[1]["operator"])
        self.assertEqual(self.call("/api/command", {"action": "HACK"})[0], 400)
        self.assertEqual(self.call("/api/command", {"action": "B"}, kind="text/plain")[0], 400)
        self.assertEqual(self.call("/api/command", {"action": "B"})[0], 200)
        self.assertEqual(self.call("/api/command", {"action": "NEXT"})[0], 409)
        self.app.poll()
        self.assertEqual(self.call("/api/state")[1]["light"]["op"], "B")
        self.assertEqual(self.call("/api/command", {"action": "RELEASE"})[0], 200)
        self.app.poll()
        text = [e["message"] for e in self.call("/api/history")[1]["events"]]
        self.assertIn("Giữ xanh đường B", text)
        self.assertNotIn("Đèn mất liên lạc với backend nên đã bỏ lệnh giữ", text)
        self.assertIn("Giữ xanh đường B", self.call("/api/history.csv")[1])
        self.call("/api/logout", {})
        self.assertEqual(self.call("/api/command", {"action": "A"})[0], 401)

    def test_timing_is_validated_and_saved(self):
        self.assertEqual(self.call("/api/timing", {"a": 20, "b": 15})[0], 401)
        self.login()
        for bad in ({"a": 4, "b": 15}, {"a": 121, "b": 15}, {"a": 20.5, "b": 15}, {"a": "20", "b": 15}, {"a": 20}):
            self.assertEqual(self.call("/api/timing", bad)[0], 400)
        self.assertEqual(self.call("/api/timing", {"a": 20, "b": 15})[0], 200)
        self.app.poll()
        self.assertEqual(self.call("/api/state")[1]["light"]["base"], {"A": 20, "B": 15})
        restarted = App(SimDevice(), self.store, "123456", "khoa-ai")
        restarted.poll()
        self.assertEqual(restarted.current["base"], {"A": 20, "B": 15})

    def test_port_cannot_be_opened_twice(self):
        with self.assertRaises(OSError):
            make_server(self.app, "127.0.0.1", self.server.server_port)

    def test_pin_lockout(self):
        for _ in range(5):
            self.assertEqual(self.call("/api/login", {"pin": "0"})[0], 401)
        self.assertEqual(self.call("/api/login", {"pin": "123456"})[0], 429)

    def test_ai_port_is_reserved_and_checked(self):
        self.assertEqual(self.call("/api/ai/count", {"a": 5, "b": 2})[0], 401)
        for bad in ({"a": -1, "b": 0}, {"a": True, "b": 0}, {"a": "5", "b": 2}, {"a": 99, "b": 0}):
            self.assertEqual(self.call("/api/ai/count", bad, X_AI_Key="khoa-ai")[0], 400)
        self.assertEqual(self.call("/api/ai/count", {"a": 5, "b": 2}, X_AI_Key="khoa-ai")[0], 200)
        self.app.poll()
        light = self.call("/api/state")[1]["light"]
        self.assertTrue(light["aiOk"])
        self.assertEqual(light["cars"], {"A": 5, "B": 2})

    def test_auto_finds_board_and_searches_again(self):
        node = ThreadingHTTPServer(("127.0.0.1", 0), type("Node", (FakeNodeMcu,), {"ctl": Controller()}))
        threading.Thread(target=node.serve_forever, daemon=True).start()
        self.assertTrue(server.is_board("127.0.0.1", node.server_port))
        self.assertFalse(server.is_board("127.0.0.1", self.server.server_port))  # máy chủ web khác
        slow = socket.create_server(("127.0.0.1", 0))  # board thật trả lời xong không đóng kết nối ngay
        self.addCleanup(slow.close)
        held = []

        def answer():
            conn = slow.accept()[0]
            held.append(conn)
            conn.recv(1024)
            conn.sendall(b'HTTP/1.0 401 Unauthorized\r\n\r\n{"error":"key"}')

        threading.Thread(target=answer, daemon=True).start()
        self.assertTrue(server.is_board("127.0.0.1", slow.getsockname()[1]))
        held[0].close()
        device = HttpDevice("auto", "khoa")
        device.port = node.server_port
        with unittest.mock.patch("server.find_board", return_value="127.0.0.1") as find, unittest.mock.patch("builtins.print"):
            for _ in range(3):
                self.assertEqual(device.state()["state"], "GREEN")
            self.assertEqual(find.call_count, 1)
            node.shutdown()
            node.server_close()
            for _ in range(3):
                with self.assertRaises(DeviceError):
                    device.state()
            self.assertEqual(find.call_count, 1)  # vừa dò xong thì chờ, không dò liên tục
            device.searched -= 10
            with self.assertRaises(DeviceError):
                device.state()
            self.assertEqual(find.call_count, 2)

    def test_nodemcu_contract_and_disconnect(self):
        self.server.shutdown()
        self.server.server_close()
        self.store.close()
        ctl = Controller()
        node = ThreadingHTTPServer(("127.0.0.1", 0), type("Node", (FakeNodeMcu,), {"ctl": ctl}))
        threading.Thread(target=node.serve_forever, daemon=True).start()
        self.start(HttpDevice(f"http://127.0.0.1:{node.server_port}", "khoa"))
        self.assertTrue(self.call("/api/state")[1]["online"])
        self.login()
        self.assertEqual(self.call("/api/command", {"action": "RED"})[0], 200)
        self.assertEqual(ctl.op, "RED")
        self.assertEqual(self.call("/api/command", {"action": "NEXT"})[0], 409)
        self.assertEqual(self.call("/api/ai/count", {"a": 4, "b": 1}, X_AI_Key="khoa-ai")[0], 200)
        self.assertEqual(ctl.cars, {"A": 4, "B": 1})
        self.assertEqual(self.call("/api/timing", {"a": 25, "b": 9})[0], 200)
        self.assertEqual(ctl.base, {"A": 25, "B": 9})
        node.shutdown()
        node.server_close()
        self.app.poll()
        self.assertFalse(self.call("/api/state")[1]["online"])
        self.assertEqual(self.call("/api/command", {"action": "A"})[0], 503)
        with self.assertRaises(DeviceError):
            self.app.device.state()


if __name__ == "__main__":
    unittest.main()
