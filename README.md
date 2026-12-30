# AI Smart Traffic Control

An **IoT-based intelligent traffic control system** that uses computer vision to monitor traffic density and dynamically adjust traffic light timing.

This project is developed as a university IoT course project with the goal of exploring how **AI, IoT, and real-time traffic monitoring** can be combined to improve traffic flow at intersections.

> **Status:** In Development

---

## 📌 Project Overview

Traditional traffic lights usually operate using fixed timing cycles, which may be inefficient when traffic density changes throughout the day.

This project proposes a smart traffic control system capable of:

- Capturing traffic data from cameras or sensors.
- Detecting and counting vehicles in real time.
- Estimating traffic density for each direction.
- Dynamically adjusting traffic light duration.
- Sending traffic information through an IoT system.
- Monitoring the system through a dashboard.

The initial implementation focuses on a **single smart intersection**, with the architecture designed to allow future expansion to multiple intersections.

---

## 🚀 Getting Started

The backend, dashboard and manual control can be tried **without any hardware**. The backend only needs Python 3.9 or later, with no extra packages.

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

### Run with the real lights (demo checklist)

First-time setup is under [Hardware](#hardware-nodemcu-v3-esp8266). After that, for every test or demo:

1. **Phone:** turn on the hotspot. Use the **2.4 GHz** band and the same name and password as `SHARED_WIFI_NAME` and `SHARED_WIFI_PASS` in `secrets.h`. The NodeMCU cannot see 5 GHz networks.
2. **Laptop:** connect to that hotspot.
3. **NodeMCU:** plug in the power. All six lamps light up one after another, then the light cycle starts. It joins the hotspot after about 10 seconds.
4. **Backend:** run this and keep the window open:

   ```bash
   python backend/server.py --device auto
   ```

5. **Dashboard:** open `http://127.0.0.1:8000`, wait for **Thiết bị: NodeMCU**, then log in with the PIN from `backend/data/config.json`.
6. **Camera (optional):** turn on the camera and choose the laptop webcam or the phone.

To stop, press `Ctrl+C` in the backend window. The lights keep running on their own.

| Problem | What to check |
| --- | --- |
| Dashboard says the connection is lost | The laptop is on the hotspot, the hotspot is on 2.4 GHz, and the NodeMCU has power |
| The NodeMCU never joins the hotspot | The hotspot name and password match `secrets.h` exactly; after changing `secrets.h`, upload the firmware again |
| It still does not join | Disconnect every device from the `DenGiaoThong` Wi-Fi; the NodeMCU stops looking for the hotspot while one is connected |
| No hotspot available | Connect the laptop to `DenGiaoThong` and use `--device http://192.168.4.1` |
| `NodeMCU trả lỗi 401` | `DEVICE_KEY` in `secrets.h` must equal `device_key` in `backend/data/config.json` |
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

The operator can enter the green time for each road (5–120 seconds, 12 by default). It takes effect immediately and is kept after a restart.

```text
green = seconds set for this road + 2 × (vehicles on this road) − (vehicles on the other road) ÷ 2
        + 8 if at least 6 vehicles are waiting
limited to 8–30 seconds, widened if the set time is outside that range
```

If no vehicle count arrives for 5 seconds, each road uses exactly the seconds set by the operator.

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

The firmware, both light modules and dashboard control have been tested on a real NodeMCU V3.

### Run the tests

```bash
python tests/test_system.py
```

---

## 🎯 Objectives

The main objectives of the project are:

1. Detect vehicles from camera/video input.
2. Count vehicles in different traffic lanes.
3. Estimate traffic density.
4. Calculate appropriate traffic light timing.
5. Control a physical traffic-light prototype using an IoT device.
6. Monitor traffic conditions and traffic-light states in real time.
7. Design the system so that it can be extended to multiple intersections.

---

## 🏗️ Proposed System Architecture

```text
Camera / Video
      │
      ▼
Computer Vision
Vehicle Detection
      │
      ▼
Vehicle Counting
      │
      ▼
Traffic Density Analysis
      │
      ▼
Traffic Control Algorithm
      │
      ├──────────────► IoT Dashboard
      │
      ▼
NodeMCU V3 (ESP8266)
      │
      ▼
Traffic Light Prototype
Red ─ Yellow ─ Green
```

---

## 🤖 AI & Computer Vision

The computer vision module is planned to detect common road vehicles such as:

- Cars
- Motorcycles
- Buses
- Trucks

A real-time object detection model such as **YOLO** can be used for vehicle detection.

Example:

```text
North Lane : 21 vehicles → High traffic
South Lane :  7 vehicles → Low traffic
East Lane  : 13 vehicles → Medium traffic
West Lane  :  5 vehicles → Low traffic
```

The detected traffic density will then be sent to the traffic control algorithm.

---

## 🚦 Adaptive Traffic Light Control

Instead of using only fixed traffic-light durations, the system will dynamically determine green-light time according to traffic conditions.

Example:

```text
High traffic density
→ Longer green-light duration

Low traffic density
→ Shorter green-light duration
```

The control algorithm must also consider safety constraints such as:

- Minimum green-light duration
- Maximum green-light duration
- Yellow-light transition time
- Avoiding conflicting green signals
- Fairness between traffic directions
- Preventing one lane from waiting indefinitely

---

## 🌐 IoT Integration

The IoT layer connects the traffic analysis system with the traffic-light controller and monitoring interface.

Possible communication architecture:

```text
AI Processing
     │
     ▼
MQTT / HTTP
     │
     ▼
IoT Controller
     │
     ├── Traffic Lights
     │
     └── Dashboard
```

The current implementation uses **HTTP** and a **NodeMCU V3 (ESP8266)**. The controller runs the light cycle by itself, so the lights keep working if the laptop disconnects.

---

## 📊 Dashboard

The monitoring dashboard is planned to display:

- Number of detected vehicles
- Traffic density for each direction
- Current traffic-light state
- Remaining traffic-light time
- Current system status
- Historical traffic information

Example:

```text
Intersection Status

North
Vehicles: 24
Density : HIGH
Light   : GREEN
Time    : 35s

East
Vehicles: 8
Density : LOW
Light   : RED
```

---

## 🛠️ Planned Technologies

### AI / Computer Vision

- Python
- OpenCV
- YOLO

### IoT

- NodeMCU V3 (ESP8266) with the Arduino framework
- PlatformIO

### Communication

- HTTP / REST API
- MQTT (possible future extension)

### Dashboard

- Python standard library backend with SQLite history
- HTML, CSS and JavaScript, no build step

---

## 🔄 System Workflow

```text
1. Capture traffic video
        ↓
2. Detect vehicles
        ↓
3. Count vehicles
        ↓
4. Calculate traffic density
        ↓
5. Determine traffic-light timing
        ↓
6. Send command to IoT controller
        ↓
7. Control traffic-light prototype
        ↓
8. Update monitoring dashboard
        ↓
9. Repeat
```

---

## ✅ Expected Results

At the end of the project, the system is expected to demonstrate the following scenario:

```text
Camera captures traffic
        ↓
AI detects vehicles
        ↓
System counts vehicles
        ↓
Traffic density is calculated
        ↓
Green-light duration is adjusted
        ↓
IoT controller changes the traffic light
        ↓
Dashboard displays the updated information
```

A successful prototype should be able to demonstrate how traffic-light timing changes when the number of vehicles in each direction changes.

---

## 🔬 Research Questions

This project also focuses on answering the following questions:

### 1. Which algorithm can be used to detect and count vehicles from cameras in real time?

The project will investigate real-time computer vision approaches for vehicle detection and counting.

### 2. What factors should be considered when automatically adjusting traffic signals?

Factors may include:

- Traffic density
- Number of vehicles
- Waiting time
- Minimum/maximum green-light duration
- Intersection safety
- Traffic fairness

### 3. How can the system be scaled to multiple intersections across a city?

The project will explore a scalable architecture where multiple IoT traffic controllers communicate with a centralized or distributed monitoring system.

---

## 📈 Future Improvements

Possible future extensions include:

- Multiple-intersection coordination
- Emergency vehicle priority
- Pedestrian detection
- Vehicle tracking
- Traffic congestion prediction
- Historical traffic analytics
- Edge AI deployment
- Centralized smart-city traffic management

---

## 📁 Project Structure

The repository structure will evolve during development.

```text
ai-smart-traffic-control/
├── backend/
│   ├── controller.py               # Traffic-light logic used by the simulation
│   └── server.py                   # API, operator login, history, device connection
├── dashboard/
│   └── index.html                  # Camera, monitoring and manual control
├── iot/
│   └── traffic_light_controller/   # NodeMCU firmware (PlatformIO)
├── tests/
│   └── test_system.py
├── run_simulation.bat
└── README.md
```

Planned: `ai/` for vehicle detection and counting, `docs/` for reports.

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

- [ ] System architecture
- [ ] Vehicle detection
- [ ] Vehicle counting
- [ ] Traffic density estimation
- [x] Adaptive traffic-light algorithm (vehicle counts tested in simulation only)
- [x] IoT communication (tested on a NodeMCU V3)
- [x] Traffic-light hardware prototype (breadboard)
- [x] Monitoring dashboard and manual control
- [ ] System integration
- [ ] Testing and evaluation
- [ ] Final documentation

---

## 📄 License

This project is developed primarily for educational and research purposes.