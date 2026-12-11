# Edge-AI Room Occupancy & Person Re-Identification System

A real-time computer-vision system that counts people entering and leaving a room, keeps a **stable identity for each person** even when tracking IDs change, and shows live occupancy analytics on a web dashboard. Optimised with **OpenVINO** for fast CPU/edge inference, designed to run on edge hardware (Raspberry Pi) and containerised with Docker for deployment on a 5G server.

---

## Features

**AI pipeline (`Python_Project/main.py`)**
- **Person detection** with YOLO11n, exported to **OpenVINO** for faster CPU inference
- **Multi-person tracking** with ByteTrack, using a tuned tracker config (`custom_bytetrack.yaml`)
- **Body Re-Identification** with deep appearance embeddings, cosine-similarity matching and **multi-frame voting** (an identity is accepted only if at least 3 of 5 frames agree, with a minimum similarity margin over the next-best match)
- **Face recognition** with InsightFace (ArcFace, `buffalo_l`), averaging several face samples per track
- **Identity fusion with face veto**: face and body must agree; a clearly different face cancels a body-only match, and conflicting results are rejected instead of guessed
- **Face quality filters**: only faces with a detection score of at least 0.65 and a size of at least 36×36 px are used for matching
- **Configurable virtual line** (horizontal or vertical) that detects ENTER / EXIT crossings; events wait until the person's identity is confirmed, then are saved with an entry snapshot
- **Reliable occupancy counting**: ENTER adds 1 and EXIT subtracts 1 (never below 0), and crossings during the per-person cooldown are delayed instead of lost
- **Dashboard connection check** at startup, with automatic reconnect and periodic stats resend if the dashboard restarts
- Settings are **reloaded every second**, so thresholds changed on the dashboard apply without restarting

**Live dashboard (`dashboard.py`)**
- Live annotated video stream
- Current occupancy, total entries, total exits and **unique persons today**
- Occupancy status: **Normal / Near Capacity / Over Capacity** (configurable thresholds)
- **Average dwell time** per visit and **estimated evacuation time**
- **Hourly average and peak occupancy** chart (time-weighted average)
- Recent events log and **per-person history** page for any date
- **Date-wise person gallery** with the photo captured at entry
- **Camera disconnected** alert (no frame for more than 5 seconds)
- **Settings page** to change room, camera, AI thresholds, alerts and theme (dark / light) at runtime, with full input validation
- **Raspberry Pi health monitoring (planned)**: endpoints and alerts for CPU temperature, CPU and RAM usage are ready; the hardware module will be added during Raspberry Pi deployment

---

## System Architecture

```
┌──────────────────┐   camera stream    ┌──────────────────────────────┐
│ Webcam / IP cam  │ ─────────────────▶ │ Python_Project/main.py       │
│ (or camera_      │                    │ YOLO11n (OpenVINO)           │
│  server.py)      │                    │ → ByteTrack → Body ReID      │
└──────────────────┘                    │ + InsightFace face matching  │
                                        │ + virtual-line ENTER / EXIT  │
                                        └──────────────┬───────────────┘
                     annotated frames (/update_frame)  │   events, embeddings,
                     live counts      (/update_stats)  │   occupancy history
                                                       ▼
┌──────────────────────────────┐            ┌──────────────────────────┐
│ dashboard.py (port 5000)     │ ◀────────▶ │ person_database.db       │
│ Flask web dashboard + APIs   │   SQLite   │ (SQLite, WAL mode)       │
└──────────────────────────────┘            └──────────────────────────┘
```

Both programs share the same `settings.json`, `person_database.db` and `captured_images/` in the project root folder.

---

## Tech Stack

| Area | Tools |
|---|---|
| Detection & tracking | YOLO11n (Ultralytics), ByteTrack |
| Inference optimisation | OpenVINO |
| Identity | Body ReID embeddings, InsightFace (ArcFace `buffalo_l`), ONNX Runtime, cosine similarity |
| Vision | OpenCV, NumPy |
| Backend | Python, Flask, SQLite, REST APIs |
| Deployment | Docker, Raspberry Pi, 5G server |

---

## Project Structure

```
edge-ai-person-reid/
├── dashboard.py                 # Flask dashboard and REST APIs (port 5000)
├── camera_server.py             # Optional: streams a laptop/USB camera as MJPEG (port 5001)
├── settings_manager.py          # Loads and saves settings.json
├── settings.json                # Room, camera, AI, alert and theme settings
├── face_test.py                 # Face recognition test script
├── face_embedding_test.py       # Face embedding test script
├── Python_Project/
│   ├── main.py                  # AI pipeline: detection, tracking, ReID, face, entry/exit
│   ├── custom_bytetrack.yaml    # Tuned ByteTrack configuration
│   └── templates/
│       ├── index.html           # Main dashboard
│       ├── gallery.html         # Date-wise person gallery
│       └── person_history.html  # Per-person event history
├── requirements.txt
└── README.md
```

Created locally at runtime (not in the repository): `person_database.db`, `captured_images/`, `Python_Project/custom_bytetrack_runtime.yaml`, `Python_Project/yolo11n.pt` and `Python_Project/yolo11n_openvino_model/`.

---

## Database

| Table | Purpose |
|---|---|
| `Persons` | One row per unique person, with stored body (ReID) and face embeddings, plus day-wise entry and exit times |
| `Events` | Every ENTER / EXIT event with Person ID and timestamp |
| `OccupancyHistory` | Occupancy value after every event, used for hourly charts |

The database contains personal data and is **not** included in this repository.

---

## Setup

```bash
git clone https://github.com/dharamveer-ai/edge-ai-person-reid.git
cd edge-ai-person-reid
pip install -r requirements.txt
```

Download YOLO11n and export it to OpenVINO (one time):

```bash
cd Python_Project
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt').export(format='openvino')"
cd ..
```

The InsightFace `buffalo_l` model downloads automatically on the first run.

Set the camera in `settings.json` → `camera.source`: `"0"` for the laptop webcam, or a stream URL such as `http://<camera-ip>:8080/video` (or `http://localhost:5001/video` when using `camera_server.py`).

## Run

Start the dashboard first, then the AI pipeline (in a second terminal):

```bash
python dashboard.py              # 1. dashboard → http://localhost:5000
python Python_Project/main.py    # 2. AI pipeline
```

Open **http://localhost:5000** in your browser.

On startup, `main.py` checks the dashboard (`/ping`) and prints **"Dashboard connected!"** and whether both programs use the same database. If the dashboard is not running yet, `main.py` keeps running and connects automatically once it starts.

**Keyboard controls** (in the terminal or the OpenCV window): `q` to stop, `r` to reset the database and captured images.

Keyboard input works on Windows (`msvcrt`) and on Linux / Raspberry Pi (`termios`), and is safely disabled inside non-interactive Docker containers.

---

## Line Crossing Setup

These values are at the start of the main loop section in `Python_Project/main.py`:

| Setting | Options | Meaning |
|---|---|---|
| `LINE_ORIENTATION` | `"horizontal"` / `"vertical"` | Horizontal: TOP → BOTTOM = ENTER. Vertical: LEFT → RIGHT = ENTER |
| `LINE_POSITION_RATIO` | `0.0` – `1.0` | Line position on screen (`0.5` = middle) |
| `TRACK_POINT` | `"center"` / `"head"` | `center` for a camera mounted above a door; `head` for testing with a laptop webcam close to the person |
| `LINE_DEADZONE` | pixels (default `30`) | The point must pass fully beyond this band (grey lines) to count, which prevents jitter |
| `EVENT_COOLDOWN_SEC` | seconds (default `2.5`) | Minimum time between two events of the same person |

Each person's label shows their current side: `[OUTSIDE]`, `[INSIDE]` or `[-]` (not yet decided).

---

## Configuration (`settings.json`)

| Section | Key settings |
|---|---|
| `room` | Name, capacity, maximum occupancy, evacuation rate per minute |
| `camera` | Source, width, height, FPS |
| `ai` | Detection confidence, detection sensitivity, tracking buffer, face / body / ReID / pose similarity thresholds |
| `alerts` | Near- and over-capacity %, Raspberry Pi temperature limit, camera disconnect alert |
| `appearance` | Dark / light theme, refresh interval |

All settings can also be changed from the dashboard's settings page.

## Environment Variables (optional)

| Variable | Default | Purpose |
|---|---|---|
| `DASHBOARD_URL` | `http://127.0.0.1:5000` | Dashboard address (use `http://dashboard:5000` in Docker) |
| `DATA_DIR` | Project root folder | Shared folder for `settings.json`, the database and captured images |
| `HEADLESS` | `0` | Set to `1` to run without the OpenCV window (servers / Docker) |

---

## Main API Endpoints

| Endpoint | Description |
|---|---|
| `/ping` | Health check; returns the dashboard's database path |
| `/video` | Live annotated video stream |
| `/update_frame`, `/update_stats` | Receive frames and live counts from `main.py` |
| `/get_stats` | Occupancy, entries, exits, unique persons today |
| `/get_room_info` | Capacity status, dwell time, evacuation time |
| `/get_occupancy_history` | Hourly average and peak occupancy for today |
| `/get_events` | Today's ENTER / EXIT events |
| `/get_gallery` | Date-wise list of persons with entry photos |
| `/person_history/<id>` | Event history of one person on a given date |
| `/get_system_health` | Camera status, plus Raspberry Pi temperature, CPU and RAM once the health module is added |
| `/get_settings`, `/save_settings` | Read and update settings |

---

## Troubleshooting

- **"Dashboard not reachable" or Gateway Timeout (504):** start `dashboard.py` first. On networks with a proxy (college / office), `main.py` already bypasses the proxy for dashboard requests. If the browser also shows a proxy error, add `127.0.0.1;localhost` to the proxy exceptions in Windows proxy settings.
- **"DIFFERENT databases" warning:** both programs must use the same project root folder, or the same `DATA_DIR`.
- **KPIs stay at 0:** no line crossing has happened yet. Check the person's label and make sure the dot passes fully beyond both grey lines.
- **Dot does not cross a horizontal line:** when sitting close to the camera, the box fills the whole frame. Use `TRACK_POINT = "head"`, stand farther back, or use a vertical line for testing.
- **Hourly average looks like 0:** the average is time-weighted over the whole hour, so short visits give very small values. Check the peak line instead.

---

## Roadmap

- [x] Detection, tracking and ReID pipeline
- [x] OpenVINO-optimised YOLO inference
- [x] Face + body identity fusion with face veto
- [x] Entry/exit counting and occupancy analytics
- [x] Web dashboard with gallery, history and camera status
- [x] Docker deployment on a 5G server
- [x] Cross-platform keyboard handling (Windows / Linux / Raspberry Pi)
- [x] Reliable dashboard connection (startup check, proxy bypass, auto-resend)
- [x] Configurable line orientation and tracking point
- [ ] Raspberry Pi health module (temperature, CPU, RAM logging)
- [ ] Fully on-device deployment on Raspberry Pi
- [ ] Multi-camera identity management

---

## Privacy

This project processes images of people. Captured photos, embeddings and the database stay on the local device and are excluded from this repository via `.gitignore`. Use it only where people have been informed and have given consent.

---

## Author

**Dharamveer** — B.Tech Electronics & Communication Engineering, IIIT Allahabad
GitHub: [dharamveer-ai](https://github.com/dharamveer-ai)
