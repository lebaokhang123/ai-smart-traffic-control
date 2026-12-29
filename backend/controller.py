"""Bộ điều khiển đèn dùng cho chế độ mô phỏng.

Cùng thuật toán với iot/traffic_light_controller/src/main.cpp. Mọi lần đổi hướng, kể cả theo lệnh
của người, đều đi qua: xanh -> vàng -> cả hai đỏ -> xanh hướng kia.
"""

YELLOW = 3
ALL_RED = 1
MIN_GREEN = 8
MAX_GREEN = 30
BASE_GREEN = 12
AI_TIMEOUT = 5    # quá số giây này không có dữ liệu AI thì dùng BASE_GREEN
OP_HOLD = 30      # lệnh của người tự hết hạn, tránh quên trả quyền
RELEASE_GREEN = 5
EPS = 1e-9

ACTIONS = ("A", "B", "RED", "NEXT", "RELEASE")


def other(road):
    return "B" if road == "A" else "A"


class Controller:
    def __init__(self):
        self.cars = {"A": 0, "B": 0}
        self.ai_age = float("inf")
        self.op = None
        self.op_left = 0.0
        self.seq = 0
        self._green("A")

    @property
    def ai_ok(self):
        return self.ai_age <= AI_TIMEOUT

    def green_time(self, road):
        if not self.ai_ok:
            return BASE_GREEN
        q = self.cars[road]
        t = BASE_GREEN + 2 * q - self.cars[other(road)] // 2 + (8 if q >= 6 else 0)
        return max(MIN_GREEN, min(MAX_GREEN, t))

    def _green(self, road):
        self.state, self.road = "GREEN", road
        self.plan = self.green_time(road)
        self.left = float(self.plan)
        self.source = "NGUOI" if self.op else "AI" if self.ai_ok else "DU_PHONG"
        self.seq += 1

    def _yellow(self):
        self.state, self.left = "YELLOW", float(YELLOW)

    def set_count(self, a, b):
        self.cars = {"A": a, "B": b}
        self.ai_age = 0.0

    def command(self, action):
        """Trả về False nếu lệnh không áp dụng được ở trạng thái hiện tại."""
        if action in ("A", "B", "RED"):
            self.op, self.op_left = action, float(OP_HOLD)
            return True
        if action == "RELEASE":
            self._release()
            return True
        if action == "NEXT" and self.state == "GREEN" and not self.op:
            self._yellow()
            return True
        return False

    def _release(self):
        if self.op:
            self.op, self.op_left = None, 0.0
            if self.state == "GREEN":
                self.left = float(RELEASE_GREEN)

    def step(self, dt):
        self.ai_age += dt
        if self.op:
            self.op_left -= dt
            if self.op_left <= EPS:
                self._release()
        if self.state == "GREEN" and self.op:
            if self.op != self.road:
                self._yellow()
            return
        self.left = max(0.0, self.left - dt)
        if self.left > EPS:
            return
        if self.state == "GREEN":
            self._yellow()
        elif self.state == "YELLOW":
            self.state, self.left = "RED", float(ALL_RED)
        elif self.op != "RED":
            self._green(self.op or other(self.road))

    def snapshot(self):
        return {
            "state": self.state, "road": self.road, "left": round(self.left, 1),
            "plan": self.plan, "source": self.source, "seq": self.seq,
            "op": self.op, "opLeft": round(self.op_left, 1),
            "cars": dict(self.cars), "aiOk": self.ai_ok,
        }
