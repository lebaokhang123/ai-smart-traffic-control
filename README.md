# AI Smart Traffic Control

An **IoT-based intelligent traffic control system** that uses computer vision to count vehicles on each road and adjust the green time of the traffic lights.

This project is developed as a university IoT course project with the goal of exploring how **AI, IoT, and real-time traffic monitoring** can be combined to improve traffic flow at intersections.

> **Status:** In development. The AI, backend and dashboard work together with simulated lights. The NodeMCU and its lights have been tested with the backend, but not yet with live AI counts.

---

## 📌 Project Overview

Traditional traffic lights usually operate using fixed timing cycles, which may be inefficient when traffic density changes throughout the day.

This project is a smart traffic control system that:

- Takes pictures from a camera, a photo or a video file.
- Detects vehicles and counts them on each road.
- Adjusts the green time according to those counts.
- Controls a physical traffic-light model through a NodeMCU.
- Shows the lights, counts and history on a web dashboard.

It controls **one intersection with two roads**, A and B.

---

## 🚀 Getting Started

The backend, dashboard and manual control can be tried **without any hardware**. The backend only needs Python 3.9 or later, with no extra packages. Vehicle counting needs the separate [AI Engine](#run-the-ai-engine).

### Run the simulation

```bash
python backend/server.py
```

On Windows you can also double-click `run_simulation.bat`. Then:

1. Open `http://127.0.0.1:8000`.
2. Get the operator PIN from `backend/data/config.json` (created on the first run, never committed).
3. Log in and try the control buttons. Visitors who are not logged in can only watch.

| Option | Purpose |
| --- | --- |
| `--device auto` | Find and control a real NodeMCU on the current Wi-Fi |
| `--device http://192.168.4.1` | Control a real NodeMCU at a known address |
| `--lan` | Let phones on the same network open the dashboard |
| `--ai http://127.0.0.1:8001` | Send pictures from the dashboard to the AI Engine |
| `--port 8000` | Change the port |

`--lan` uses plain HTTP, so only use it on a trusted network.

### Run the AI Engine

This needs Python 3.11. The YOLO11-S model is already in the repository. In PowerShell, from the repository root, install it once:

```powershell
py -3.11 -m venv ai/.venv
.\ai\.venv\Scripts\python.exe -m pip install -r ai/engine/analyze/requirements.txt
```

Start the AI Engine with the counting regions for the demo clips and keep the window open:

```powershell
.\ai\.venv\Scripts\python.exe -m ai.engine.analyze.serve --cameras ai/engine/analyze/cameras.demo-clip.json
```

In a second window, start the backend:

```powershell
python backend/server.py --ai http://127.0.0.1:8001
```

Log in, choose **Video** and open `uit_conghoa_uttich_1715_s350_e370.mp4` from `ai/dataset/test/vietnam_raw/clips/`. In this clip, roads A and B are the two sides of one divided road, not two crossing roads.

Counting regions belong to one camera angle. For any other video or camera, draw new ones as described in the [AI Engine guide](ai/engine/analyze/README.md).

### Run with the real lights (demo checklist)

First-time setup is under [Hardware](#hardware-nodemcu-v3-esp8266). After that, for every test or demo:

1. **Phone:** turn on the hotspot. Use the **2.4 GHz** band and the same name and password as `SHARED_WIFI_NAME` and `SHARED_WIFI_PASS` in `secrets.h`. The NodeMCU cannot see 5 GHz networks.
2. **Laptop:** connect to that hotspot.
3. **NodeMCU:** plug in the power. All six lamps light up one after another, then the light cycle starts. It joins the hotspot after about 10 seconds.
4. **AI Engine:** start it as shown [above](#run-the-ai-engine). Skip this step for manual control only.
5. **Backend:** run this and keep the window open. Leave out `--ai` if the AI Engine is not running:

   ```bash
   python backend/server.py --device auto --ai http://127.0.0.1:8001
   ```

6. **Dashboard:** open `http://127.0.0.1:8000`, wait for **Thiết bị: NodeMCU**, then log in with the PIN from `backend/data/config.json`.
7. **Picture source:** open the demo video. A live camera can be used instead, but it needs its own counting regions and has not been tested with the AI yet.

To stop, press `Ctrl+C` in both windows. The lights keep running on their own.

| Problem | What to check |
| --- | --- |
| Dashboard says the connection is lost | The laptop is on the hotspot, the hotspot is on 2.4 GHz, and the NodeMCU has power |
| The NodeMCU never joins the hotspot | The hotspot name and password match `secrets.h` exactly; after changing `secrets.h`, upload the firmware again |
| It still does not join | Disconnect every device from the `DenGiaoThong` Wi-Fi; the NodeMCU stops looking for the hotspot while one is connected |
| No hotspot available | Connect the laptop to `DenGiaoThong` and use `--device http://192.168.4.1` |
| `NodeMCU trả lỗi 401` | `DEVICE_KEY` in `secrets.h` must equal `device_key` in `backend/data/config.json` |
| No vehicle counts appear | The AI Engine window is open, the backend was started with `--ai`, and an operator is logged in |
| Port 8000 is already in use | Close the other backend window, or add `--port 8010` |
| `python` is not found on Windows | Use `py` instead, or a specific version such as `py -3.11` |

Only one laptop should control the NodeMCU at a time. `--device auto` checks every address on the current network, so use it on your own hotspot rather than on school or café Wi-Fi. The lights do not need Internet access.

### Manual control

| Action | Effect |
| --- | --- |
| Hold green A / B | Switches to that road and keeps it green |
| Stop both roads | Keeps both roads red |
| Next phase | Ends the current green early |
| Return to automatic | Gives control back to the automatic cycle |

Operator commands take priority over automatic control and stay active, with no countdown, until the operator returns to automatic. If the lights lose contact with the backend for 10 seconds, they return to automatic by themselves. Every change of direction still goes through yellow (3 s) and all-red (1 s).

### Camera, photo and video

The dashboard shows one picture source at a time: a live camera, a photo or a video file. Files can also be dragged onto the picture area. Photos and videos are opened by the browser and are not uploaded or stored as whole files.

With `--ai`, and while an operator is logged in, the browser sends about two JPEG frames per second to the backend. The backend forwards each frame to `POST /v1/analyze` as described in `AI_ENGINE.md` v1.0, shows the result, and passes the vehicle counts to the lights. Frames are never saved.

- Road A uses the `north` count and road B uses `east`. To change this, add `"ai_map": {"a": "north", "b": "east"}` to `backend/data/config.json`.
- If either road is `unavailable`, or the AI fails, no count is sent. The lights return to the set seconds after 5 seconds without data.
- Counts above 40 are sent to the lights as 40. The dashboard still shows the real count.
- Browsers only allow the camera on `http://127.0.0.1` or HTTPS, so use the camera on the laptop that runs the backend. A phone can be used as a webcam connected to that laptop.

### Automatic timing

The operator can enter the green time for each road (5–120 seconds, 12 by default). It is kept after a restart. With AI counts it applies from the next green; without them it also changes the current green.

```text
green = seconds set for this road + 2 × (vehicles on this road) − (vehicles on the other road) ÷ 2
        + 8 if at least 6 vehicles are waiting
limited to 8–30 seconds, widened if the set time is outside that range
```

The green time is fixed when the light turns green, so new counts affect the next green, not the current one. If no vehicle count arrives for 5 seconds, each road uses exactly the seconds set by the operator.

### Backend API

| Method and path | Access | Purpose |
| --- | --- | --- |
| `GET /api/state` | Public | Current lights, timer and connection state |
| `GET /api/history` | Public | Latest 30 events |
| `GET /api/history.csv` | Public | Full history for reports |
| `POST /api/login`, `/api/logout` | PIN | Operator session |
| `POST /api/command` | Operator | `{"action": "A"}`; also `B`, `RED`, `NEXT`, `RELEASE` |
| `POST /api/timing` | Operator | Green seconds in automatic mode: `{"a": 20, "b": 15}` |
| `POST /api/frame` | Operator | One JPEG frame up to 2 MB, with an `X-Stream` header that changes for each new source |
| `POST /api/ai/count` | `X-AI-Key` header | Alternative input for an AI program that reads its own camera: `{"a": 5, "b": 2}`, about once per second |

Except for `/api/frame`, `POST` requests must be JSON. The AI key is `ai_key` in `backend/data/config.json`.

### Hardware (NodeMCU V3, ESP8266)

| Light module pin | Road A | Road B |
| --- | --- | --- |
| R | D1 | D6 |
| Y | D2 | D7 |
| G | D5 | D8 |
| GND | G through a 220 Ω resistor | G through a second 220 Ω resistor |

1. Copy `iot/traffic_light_controller/include/secrets.example.h` to `secrets.h` in the same folder and change its values.
2. Set `DEVICE_KEY` to the `device_key` value from `backend/data/config.json`.
3. Build and upload with PlatformIO: `pio run -d iot/traffic_light_controller -t upload`.
4. Connect the laptop to the NodeMCU Wi-Fi, then run the backend with `--device http://192.168.4.1`.

**Sharing one network with a phone.** The laptop loses Internet and the phone while it is on the NodeMCU Wi-Fi. To keep them, set `SHARED_WIFI_NAME` and `SHARED_WIFI_PASS` in `secrets.h` to a **2.4 GHz** network, such as a phone hotspot, and upload again. Connect the laptop to the same network and use `--device auto`, which searches the current network for the NodeMCU. The IP address is also printed on the serial monitor (115200 baud). The NodeMCU's own Wi-Fi stays available as a fallback.

The firmware, both light modules and dashboard control have been tested on a real NodeMCU V3. Timing from live AI counts has only been tested with simulated lights.

### Run the tests

Backend and simulated lights:

```bash
python tests/test_system.py
```

AI Engine:

```powershell
.\ai\.venv\Scripts\python.exe -m unittest discover -s ai/engine/tests
```

---

## 🎯 Objectives

The main objectives of the project are:

1. Detect vehicles from camera/video input.
2. Count the vehicles on each road.
3. Calculate appropriate traffic light timing.
4. Control a physical traffic-light prototype using an IoT device.
5. Monitor vehicle counts and traffic-light states in real time.
6. Study how the system could be extended to multiple intersections.

---

## 🏗️ System Architecture

```text
Camera / Photo / Video
      │
      ▼
Dashboard (browser)
      │  about 2 JPEG frames per second
      ▼
Backend (laptop) ◄──── HTTP ────► AI Engine (laptop)
      │                           detects vehicles, counts per road
      │  vehicle counts, operator commands
      ▼
NodeMCU V3 (ESP8266)
      │  calculates the green time, runs the light cycle
      ▼
Traffic-light model
Red ─ Yellow ─ Green
```

The AI Engine only counts vehicles. It never controls the lights. The NodeMCU runs the light cycle by itself, so the lights keep working if the laptop disconnects.

---

## 🤖 AI & Computer Vision

The AI Engine uses a **YOLO11-S** model fine-tuned on the UVH-26-MV dataset and exported to ONNX. It runs on a laptop CPU and detects four classes: motorcycles, cars, buses and trucks.

Each road has a region drawn on the picture. A vehicle belongs to the region that contains the middle of the bottom edge of its box, and is counted once per frame.

| Result of the ONNX model on 600 validation images | Value |
| --- | --- |
| mAP50–95 | 69.53% |
| mAP50 | 85.67% |
| F1 (macro) | 75.89% |
| Mean absolute counting error | 3.025 vehicles per image |

These images were also used to choose the model checkpoint, so they are not an independent test. YOLO11-S was chosen over DAMO-YOLO-T and RT-DETRv2-S because it had the lowest counting error. See the [AI documentation](ai/README.md) for the comparison.

Current limits:

- There is no vehicle tracking. Each frame is counted separately, so counts can change slightly between frames.
- Vehicles hidden behind others, or in dark pictures, can be missed.
- Traffic density levels are not calibrated, so the dashboard shows counts only. Density does not affect the lights.

---

## 🚦 Adaptive Traffic Light Control

A road with more vehicles gets a longer green, and vehicles waiting on the other road shorten it. With the default 12 seconds set for both roads:

| Vehicles on A | Vehicles on B | Green for A | Green for B |
| --- | --- | --- | --- |
| 0 | 0 | 12 s | 12 s |
| 3 | 3 | 17 s | 17 s |
| 2 | 10 | 11 s | 30 s |

The formula is under [Automatic timing](#automatic-timing). Safety and fairness rules:

- The green time has a minimum and a maximum.
- The two roads take turns in automatic mode, so neither waits indefinitely.
- Every change goes through 3 seconds of yellow and 1 second of all-red, so both roads are never green together.
- Without recent counts, the lights use the seconds set by the operator.

---

## 🌐 IoT Integration

The backend and the **NodeMCU V3 (ESP8266)** communicate over **HTTP** on the same Wi-Fi network. The backend sends vehicle counts, green times and operator commands, and reads the light state back. Requests to the NodeMCU are protected by a device key.

---

## 📊 Dashboard

The dashboard shows:

- The camera, photo or video being analysed
- Number of vehicles on each road
- Current light and remaining time
- Connection state of the lights and the AI
- Event history, with CSV download

After logging in with the PIN, the operator can also control the lights and set the green times.

---

## 🛠️ Technologies

### AI / Computer Vision

- Python 3.11
- YOLO11-S
- ONNX Runtime (CPU)
- OpenCV
- FastAPI

### IoT

- NodeMCU V3 (ESP8266) with the Arduino framework
- PlatformIO

### Communication

- HTTP / REST API

### Dashboard

- Python standard library backend with SQLite history
- HTML, CSS and JavaScript, no build step

---

## 🔄 System Workflow

1. The browser takes a frame from the camera, photo or video.
2. The backend sends the frame to the AI Engine.
3. The AI Engine detects the vehicles and counts them on each road.
4. The backend sends the counts to the lights.
5. When a road turns green, its green time is calculated from the latest counts.
6. The dashboard shows the new state, and the process repeats.

---

## ✅ Results So Far

With the demo clip, simulated lights and 12 seconds set for both roads, road A had fewer vehicles and got 8 seconds of green. Road B had more and got 30 seconds.

The same test with the real NodeMCU and lights has not been done yet.

---

## 🔬 Research Questions

This project also looks at the following questions:

### 1. Which algorithm can be used to detect and count vehicles from cameras in real time?

Three models were trained and compared: YOLO11-S, DAMO-YOLO-T and RT-DETRv2-S. YOLO11-S had the lowest counting error and is the one in use. RT-DETRv2-S had the highest mAP. See the [comparison](ai/README.md).

### 2. What factors should be considered when automatically adjusting traffic signals?

The system currently considers:

- Number of vehicles on each road
- Green time set by the operator
- Minimum and maximum green time
- Yellow and all-red time for safety
- Taking turns, so that neither road waits indefinitely

It does not measure how long each vehicle has waited.

### 3. How can the system be scaled to multiple intersections across a city?

This is not implemented. One possible design gives each intersection its own controller, which keeps running by itself, and connects all controllers to a central monitoring system.

---

## 📈 Future Improvements

Possible future extensions include:

- Multiple-intersection coordination
- Emergency vehicle priority
- Pedestrian detection
- Vehicle tracking, such as ByteTrack
- Calibrated traffic density levels
- MQTT communication
- Traffic congestion prediction
- Historical traffic analytics
- Edge AI deployment
- Centralized smart-city traffic management

---

## 📁 Project Structure

```text
ai-smart-traffic-control/
├── ai/
│   ├── benchmark/                  # Model comparison, results and the ONNX model
│   ├── dataset/                    # Dataset settings, test images and clips
│   ├── engine/
│   │   ├── analyze/                # AI Engine used by the backend
│   │   ├── yolo_demo/              # Standalone detection demo
│   │   └── tests/
│   └── training/                   # Model source and licences
├── backend/
│   ├── controller.py               # Traffic-light logic used by the simulation
│   └── server.py                   # API, operator login, history, device connection
├── dashboard/
│   └── index.html                  # Camera, monitoring and manual control
├── iot/
│   └── traffic_light_controller/   # NodeMCU firmware (PlatformIO)
├── tests/
│   └── test_system.py
├── AI_ENGINE.md                    # API between the backend and the AI Engine
├── run_simulation.bat
└── README.md
```

---

## 🌿 Branch Workflow

```text
feature/<name>  →  develop  →  main
```

1. Create each feature branch from `develop`.
2. Open a pull request into `develop` when the feature is finished.
3. Merge `develop` into `main` only when `develop` is stable.

Commit messages start with a type such as `feat:`, `fix:`, `docs:` or `chore:`.

---

## 👥 Team

This project is developed as part of the **IoT and Applications** course.

Team members and responsibilities will be updated as development progresses.

---

## 📝 Development Status

- [x] System architecture
- [x] Vehicle detection (YOLO11-S, ONNX)
- [x] Vehicle counting for each road
- [x] Adaptive traffic-light algorithm (AI counts tested with simulated lights only)
- [x] IoT communication (tested on a NodeMCU V3)
- [x] Traffic-light hardware prototype (breadboard)
- [x] Monitoring dashboard and manual control
- [x] AI, backend and dashboard integration (simulated lights)
- [ ] Full integration with AI counts and the real lights
- [ ] Long continuous run and final evaluation
- [ ] Final report

Traffic density levels are not part of the current system.

---

## 📄 License

This project is developed primarily for educational and research purposes.