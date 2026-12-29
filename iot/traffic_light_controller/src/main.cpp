// Đèn giao thông thông minh - NodeMCU V3 (ESP8266)
// Mỗi module đèn: GND phải đi qua một điện trở 220 ohm.
// NodeMCU tự chạy đèn an toàn; backend trên laptop chỉ gửi lệnh và số xe.
// Cùng thuật toán với backend/controller.py.
#include <Arduino.h>
#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>
#include "secrets.h"  // Tạo từ include/secrets.example.h

const uint8_t PINS[2][3] = {{D1, D2, D5}, {D6, D7, D8}};  // [A, B] x {đỏ, vàng, xanh}

const long YELLOW_MS = 3000, ALL_RED_MS = 1000, RELEASE_GREEN_MS = 5000, OP_HOLD_MS = 30000;
const int MIN_GREEN = 8, MAX_GREEN = 30, BASE_GREEN = 12, MAX_CARS = 40;
const uint32_t AI_TIMEOUT_MS = 5000;

enum State { RED, YELLOW, GREEN };               // Trùng thứ tự đèn trong PINS
enum Op { OP_NONE, OP_A, OP_B, OP_RED };         // Lệnh của người điều hành
const char *STATE_NAME[] = {"RED", "YELLOW", "GREEN"};

State state = GREEN;
Op op = OP_NONE;
int road = 0, plan = BASE_GREEN;                 // road: 0 = A, 1 = B
long leftMs = 0, opLeftMs = 0;
int cars[2] = {0, 0};
bool aiFresh = false;
uint32_t aiAt = 0, lastMs = 0, seq = 0;
const char *source = "DU_PHONG";
ESP8266WebServer server(80);

void showLamps() {
  int want[2] = {RED, RED};
  want[road] = state;
  // Tắt đèn cũ trước, bật đèn mới sau
  for (int r = 0; r < 2; r++)
    for (int i = 0; i < 3; i++)
      if (i != want[r]) digitalWrite(PINS[r][i], LOW);
  for (int r = 0; r < 2; r++) digitalWrite(PINS[r][want[r]], HIGH);
}

int greenTime(int r) {
  if (!aiFresh) return BASE_GREEN;
  int q = cars[r];
  return constrain(BASE_GREEN + 2 * q - cars[1 - r] / 2 + (q >= 6 ? 8 : 0), MIN_GREEN, MAX_GREEN);
}

void enterGreen(int r) {
  state = GREEN;
  road = r;
  plan = greenTime(r);
  leftMs = plan * 1000L;
  source = op != OP_NONE ? "NGUOI" : aiFresh ? "AI" : "DU_PHONG";
  seq++;
  showLamps();
}

void enterYellow() {
  state = YELLOW;
  leftMs = YELLOW_MS;
  showLamps();
}

void release() {
  if (op == OP_NONE) return;
  op = OP_NONE;
  opLeftMs = 0;
  if (state == GREEN) leftMs = RELEASE_GREEN_MS;
}

void step(long dt) {
  if (aiFresh && millis() - aiAt > AI_TIMEOUT_MS) aiFresh = false;
  if (op != OP_NONE && (opLeftMs -= dt) <= 0) release();
  if (state == GREEN && op != OP_NONE) {
    if (op != (road == 0 ? OP_A : OP_B)) enterYellow();  // Đổi hướng luôn qua vàng
    return;
  }
  leftMs = max(0L, leftMs - dt);
  if (leftMs > 0) return;
  if (state == GREEN) enterYellow();
  else if (state == YELLOW) { state = RED; leftMs = ALL_RED_MS; showLamps(); }
  else if (op != OP_RED) enterGreen(op == OP_A ? 0 : op == OP_B ? 1 : 1 - road);
}

// ---------- API cho backend ----------
bool allowed() {
  if (server.header("X-Key") == DEVICE_KEY) return true;
  server.send(401, "application/json", "{\"error\":\"key\"}");
  return false;
}

void sendState() {
  const char *OPS[] = {"null", "\"A\"", "\"B\"", "\"RED\""};
  char out[260];
  snprintf(out, sizeof(out),
           "{\"state\":\"%s\",\"road\":\"%s\",\"left\":%.1f,\"plan\":%d,\"source\":\"%s\",\"seq\":%lu,"
           "\"op\":%s,\"opLeft\":%.1f,\"cars\":{\"A\":%d,\"B\":%d},\"aiOk\":%s}",
           STATE_NAME[state], road == 0 ? "A" : "B", leftMs / 1000.0, plan, source, (unsigned long)seq,
           OPS[op], opLeftMs / 1000.0, cars[0], cars[1], aiFresh ? "true" : "false");
  server.send(200, "application/json", out);
}

void handleCommand() {
  if (!allowed()) return;
  String c = server.arg("op");
  if (c == "A" || c == "B" || c == "RED") {
    op = c == "A" ? OP_A : c == "B" ? OP_B : OP_RED;
    opLeftMs = OP_HOLD_MS;
  } else if (c == "RELEASE") {
    release();
  } else if (c == "NEXT") {
    if (state != GREEN || op != OP_NONE) return server.send(409, "application/json", "{\"error\":\"state\"}");
    enterYellow();
  } else {
    return server.send(400, "application/json", "{\"error\":\"op\"}");
  }
  sendState();
}

void handleCount() {
  if (!allowed()) return;
  if (!server.hasArg("a") || !server.hasArg("b")) return server.send(400, "application/json", "{\"error\":\"a, b\"}");
  cars[0] = constrain((int)server.arg("a").toInt(), 0, MAX_CARS);
  cars[1] = constrain((int)server.arg("b").toInt(), 0, MAX_CARS);
  aiAt = millis();
  aiFresh = true;
  sendState();
}

void setup() {
  Serial.begin(115200);
  for (auto &r : PINS)
    for (uint8_t pin : r) { pinMode(pin, OUTPUT); digitalWrite(pin, LOW); }
  // Thử dây: lần lượt đỏ, vàng, xanh của A rồi của B
  for (auto &r : PINS)
    for (uint8_t pin : r) { digitalWrite(pin, HIGH); delay(500); digitalWrite(pin, LOW); }

  WiFi.persistent(false);
  WiFi.mode(WIFI_AP);
  WiFi.softAP(WIFI_NAME, WIFI_PASS);
  const char *headers[] = {"X-Key"};
  server.collectHeaders(headers, 1);
  server.on("/state", HTTP_GET, [] { if (allowed()) sendState(); });
  server.on("/command", HTTP_POST, handleCommand);
  server.on("/count", HTTP_POST, handleCount);
  server.begin();
  Serial.printf("\nDen giao thong san sang: http://%s\n", WiFi.softAPIP().toString().c_str());
  enterGreen(0);
  lastMs = millis();
}

void loop() {
  server.handleClient();
  uint32_t now = millis();
  if (now - lastMs >= 20) {
    step((long)(now - lastMs));
    lastMs = now;
  }
}
