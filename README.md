# Edge-AI Room Occupancy & Person Re-Identification System

A real-time computer-vision system that counts people entering and leaving a room, keeps a **stable identity for each person** even when tracking IDs change, and shows live occupancy analytics on a web dashboard. Designed to run on edge hardware (Raspberry Pi) and containerised with Docker for deployment on a 5G server.

---

## Features

**AI pipeline**
- **Person detection** with YOLO (Ultralytics)
- **Multi-person tracking** with ByteTrack
- **Person Re-Identification (ReID)** using deep-learning appearance embeddings and cosine-similarity matching, with a multi-pose gallery per person
- **Face recognition** as a second identity signal, with automatic fallback to ReID when the face is not clearly visible
- **Quality filters** (crop size, blur) so only reliable crops are used for identity matching
- **Virtual doorway** that detects ENTER / EXIT events and maps temporary Track IDs to permanent Person IDs

**Live dashboard (Flask)**
- Live annotated video stream with the room name overlay
- Current occupancy, total entries, total exits and **unique persons today**
- Occupancy status: **Normal / Near Capacity / Over Capacity** (configurable thresholds)
- **Average dwell time** per visit and **estimated evacuation time**
- **Hourly average and peak occupancy** chart (time-weighted average)
- Recent events log and **per-person history** page for any date
- **Date-wise person gallery** with the photo captured at entry
- **Camera disconnected** alert (no frame for more than 5 seconds)
- **Raspberry Pi health monitoring (planned)**: the dashboard already has endpoints and alerts for CPU temperature, CPU and RAM usage; the hardware module will be added during Raspberry Pi deployment
- **Settings page** to change room, camera, AI thresholds, alerts and theme (dark / light) at runtime, with full input validation

---

## System Architecture

```
┌──────────────────┐      MJPEG stream      ┌──────────────────────────┐
│ camera_server.py │ ─────────────────────▶ │ main.py (AI pipeline)    │
│ (port 5001)      │   /video               │ YOLO → ByteTrack → ReID  │
└──────────────────┘                        │ + Face recognition       │
                                            │ + Entry/Exit logic       │
                                            └──────────┬───────────────┘
                                                       │
                         frames (/update_frame)        │  ENTER / EXIT events
                         stats  (/update_stats)        │
                                                       ▼
┌──────────────────────────────┐            ┌──────────────────────────┐
│ dashboard.py (port 5000)     │ ◀────────▶ │ person_database.db       │
│ Flask web dashboard + APIs   │   SQLite   │ (SQLite)                 │
└──────────────────────────────┘            └──────────────────────────┘
```

1. **`camera_server.py`** streams the camera as MJPEG on port 5001 (any IP camera URL also works).
2. **`main.py`** reads the stream, runs detection, tracking and identity matching, writes ENTER/EXIT events to SQLite, and pushes annotated frames and live counts to the dashboard.
3. **`dashboard.py`** serves the web dashboard on port 5000 and computes analytics from the database.

---

## Tech Stack

| Area | Tools |
|---|---|
| Detection & tracking | YOLO (Ultralytics), ByteTrack |
| Identity | Person ReID embeddings, face recognition, cosine similarity |
| Vision | OpenCV, NumPy |
| Backend | Python, Flask, SQLite |
| Deployment | Docker, Raspberry Pi, 5G server |

---

## Project Structure

```
edge-ai-person-reid/
├── main.py                  # AI pipeline: detection, tracking, ReID, entry/exit
├── dashboard.py             # Flask dashboard and REST APIs
├── camera_server.py         # Streams the laptop/USB camera as MJPEG
├── settings_manager.py      # Loads and saves settings.json
├── settings.json            # Room, camera, AI, alert and theme settings
├── face_test.py             # Face recognition test script
├── face_embedding_test.py   # Face embedding test script
├── Python_Project/templates/
│   ├── index.html           # Main dashboard
│   ├── gallery.html         # Date-wise person gallery
│   └── person_history.html  # Per-person event history
├── requirements.txt
└── README.md
```

---

## Database

| Table | Purpose |
|---|---|
| `Persons` | One record per unique person |
| `Events` | ENTER / EXIT events with Person ID and timestamp |
| `Embeddings` | Stored ReID / face embeddings for matching |
| `OccupancyHistory` | Occupancy value over time, used for hourly charts |

The database file is created locally and is **not** included in this repository, because it contains personal data.

---

## Setup

```bash
git clone https://github.com/dharamveer-ai/edge-ai-person-reid.git
cd edge-ai-person-reid
pip install -r requirements.txt
```

Edit `settings.json` and set `camera.source` to your camera: `"0"` for the laptop webcam, or a stream URL such as `http://<camera-ip>:8080/video`.

YOLO weights (`yolo11n.pt`) download automatically on the first run.

## Run

Open three terminals:

```bash
python camera_server.py   # 1. camera stream  → http://localhost:5001/video
python main.py            # 2. AI pipeline
python dashboard.py       # 3. dashboard      → http://localhost:5000
```

Then open **http://localhost:5000** in your browser.

---

## Configuration (`settings.json`)

| Section | Key settings |
|---|---|
| `room` | Name, capacity, maximum occupancy, evacuation rate per minute |
| `camera` | Source, width, height, FPS |
| `ai` | Detection confidence, tracking buffer, face / body / ReID / pose similarity thresholds |
| `alerts` | Near- and over-capacity %, Raspberry Pi temperature limit, camera disconnect alert |
| `appearance` | Dark / light theme, refresh interval |

All settings can also be changed from the dashboard's settings page.

---

## Main API Endpoints

| Endpoint | Description |
|---|---|
| `/video` | Live annotated video stream |
| `/get_stats` | Occupancy, entries, exits, unique persons today |
| `/get_room_info` | Capacity status, dwell time, evacuation time |
| `/get_occupancy_history` | Hourly average and peak occupancy for today |
| `/get_events` | Today's ENTER / EXIT events |
| `/get_gallery` | Date-wise list of persons with entry photos |
| `/person_history/<id>` | Event history of one person on a given date |
| `/get_system_health` | Camera status, plus Raspberry Pi temperature, CPU and RAM once the health module is added |
| `/get_settings`, `/save_settings` | Read and update settings |

---

## Roadmap

- [x] Detection, tracking and ReID pipeline
- [x] Face + ReID identity fusion
- [x] Entry/exit counting and occupancy analytics
- [x] Web dashboard with gallery, history and camera status
- [x] Docker deployment on a 5G server
- [ ] Raspberry Pi health module (temperature, CPU, RAM logging)
- [ ] Fully on-device deployment on Raspberry Pi
- [ ] Multi-camera identity management

---

## Privacy

This project processes images of people. Captured photos, embeddings and the database stay on the local device and are excluded from this repository. Use it only where people have been informed and have given consent.

---

## Author

**Dharamveer** — B.Tech Electronics & Communication Engineering, IIIT Allahabad
GitHub: [dharamveer-ai](https://github.com/dharamveer-ai)
