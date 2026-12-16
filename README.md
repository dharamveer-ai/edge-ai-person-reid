# Edge-AI Room Occupancy & Person Re-Identification System

A real-time computer-vision system that counts people entering and leaving a room, keeps a **stable identity for each person** even when tracking IDs change, and shows live occupancy analytics on a web dashboard. Optimised with **OpenVINO** for fast CPU/edge inference, packaged with **Docker Compose**, and deployed on a **Raspberry Pi** (on-device) and on an **Ubuntu PC** and a **5G lab server** (Docker).

---

## Features

**AI pipeline (`Python_Project/main.py`)**
- **Person detection** with YOLO11n, exported to **OpenVINO** for faster CPU inference
- **Multi-person tracking** with ByteTrack, using a tuned tracker config (`custom_bytetrack.yaml`)
- **Body Re-Identification** with deep appearance embeddings, cosine-similarity matching and **multi-frame voting** (an identity is accepted only if at least 3 of 5 frames agree, with a minimum similarity margin over the next-best match)
- **Face recognition** with InsightFace (ArcFace, `buffalo_l`), averaging several face samples per track
- **Identity fusion with face veto**: face and body must agree; a clearly different face cancels a body-only match, and conflicting results are rejected instead of guessed
- **Face quality filters**: only faces with a detection score of at least 0.65 and a size of at least 36×36 px are used for matching
- **Configurable virtual line** (horizontal or vertical) with a configurable ENTER direction; events wait until the person's identity is confirmed, then are saved with an entry snapshot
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
- **Raspberry Pi health monitoring (planned)**: endpoints and alerts for CPU temperature, CPU and RAM usage are ready; the hardware module is still to be added

---

## System Architecture

```
┌──────────────────┐   camera stream    ┌──────────────────────────────┐
│ IP / 5G camera   │ ─────────────────▶ │ Python_Project/main.py       │
│ (RTSP), webcam,  │                    │ YOLO11n (OpenVINO)           │
│ or video file    │                    │ → ByteTrack → Body ReID      │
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

Both programs share the same `settings.json`, `person_database.db` and `captured_images/`: the project root folder when run locally, or the `data/` folder when run with Docker.

---

## Tech Stack

| Area | Tools |
|---|---|
| Detection & tracking | YOLO11n (Ultralytics), ByteTrack |
| Inference optimisation | OpenVINO |
| Identity | Body ReID embeddings, InsightFace (ArcFace `buffalo_l`), ONNX Runtime, cosine similarity |
| Vision | OpenCV, NumPy |
| Backend | Python, Flask, SQLite, REST APIs |
| Deployment | Docker, Docker Compose, Raspberry Pi, 5G server |

---

## Deployment Environments

| Environment | How it runs | Notes |
|---|---|---|
| Windows laptop | Python directly | Development and testing with a webcam or a video file |
| Raspberry Pi | Full pipeline on the device | See "Setup (without Docker)". The Docker image in this repository is built for x86-64; on ARM64 run with Python or build the image on the Pi itself |
| Ubuntu PC | Docker Compose | No webcam, so it uses a video file or an RTSP source |
| 5G lab server (Ubuntu 20.04) | Docker Compose | IP camera read over RTSP; the dashboard is opened from other lab computers |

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
├── Dockerfile                   # Image for both the dashboard and the AI pipeline
├── docker-compose.yml           # Two services: dashboard and ai
├── .dockerignore                # Keeps personal data out of the image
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

Created at runtime (not in the repository): `person_database.db`, `captured_images/`, `data/` (Docker), `Python_Project/custom_bytetrack_runtime.yaml`, `Python_Project/yolo11n.pt` and `Python_Project/yolo11n_openvino_model/`.

---

## Database

| Table | Purpose |
|---|---|
| `Persons` | One row per unique person, with stored body (ReID) and face embeddings, plus day-wise entry and exit times |
| `Events` | Every ENTER / EXIT event with Person ID and timestamp |
| `OccupancyHistory` | Occupancy value after every event, used for hourly charts |

The database contains personal data and is **not** included in this repository.

---

## Setup (without Docker)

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

Set the camera in `settings.json` → `camera.source`: `"0"` for the laptop webcam, an RTSP link such as `rtsp://user:password@<camera-ip>:554/stream1`, a stream URL such as `http://<camera-ip>:8080/video` (or `http://localhost:5001/video` when using `camera_server.py`), or a video file path for testing.

## Run (without Docker)

Start the dashboard first, then the AI pipeline (in a second terminal):

```bash
python dashboard.py              # 1. dashboard → http://localhost:5000
python Python_Project/main.py    # 2. AI pipeline
```

Open **http://localhost:5000** in your browser.

On startup, `main.py` checks the dashboard (`/ping`) and prints **"Dashboard connected!"** and whether both programs use the same database. If the dashboard is not running yet, `main.py` keeps running and connects automatically once it starts.

**Keyboard controls** (in the terminal or the OpenCV window): `q` to stop, `r` to reset the database and captured images. Keyboard input works on Windows (`msvcrt`) and on Linux / Raspberry Pi (`termios`), and is safely disabled inside Docker containers.

---

## Run with Docker

The project runs as two containers built from the same image:

| Service | Command | Purpose |
|---|---|---|
| `dashboard` | `python dashboard.py` | Web dashboard on port 5000 |
| `ai` | `python Python_Project/main.py` | Detection, tracking and Re-ID (runs headless) |

Both containers share the `data/` folder, which holds `settings.json`, `person_database.db` and `captured_images/`. The data stays on the host and is never copied into the image.

**Prerequisites:** Docker Engine with the Compose plugin (`docker compose version` must work) and Git. On Ubuntu, follow the [official install guide](https://docs.docker.com/engine/install/ubuntu/), then allow your user to run Docker without `sudo`:

```bash
sudo usermod -aG docker $USER    # then log out and log in again
docker run --rm hello-world
```

**1. Get the code and prepare the data folder**

```bash
git clone https://github.com/dharamveer-ai/edge-ai-person-reid.git
cd edge-ai-person-reid
mkdir -p data
cp settings.json data/
```

**2. Set the camera** in `data/settings.json` → `camera.source`:

```json
"source": "rtsp://username:password@CAMERA-IP:554/stream1"
```

For a quick test without a camera, put a video in `data/` and use `"source": "/data/test.mp4"`. If the password contains special characters, encode them (`@` → `%40`, `#` → `%23`).

**3. Build and start**

```bash
docker compose up -d --build
docker compose logs -f ai
```

The first build downloads PyTorch (CPU), OpenVINO and the YOLO model, and can take a while on a slow network. Open `http://SERVER-IP:5000` in a browser.

| Task | Command |
|---|---|
| Stop and remove the containers (the image, `data/` and the model volume are kept) | `docker compose down` |
| Change the camera source | edit `data/settings.json`, then `docker compose restart ai` |
| Update after `git pull` | `docker compose up -d --build` |
| Start only the dashboard | `docker compose up -d dashboard` |
| View logs | `docker compose logs -f ai` or `docker compose logs -f dashboard` |

Notes:
- The image uses CPU-only PyTorch and OpenVINO, so no GPU is required. The time zone is set to `Asia/Kolkata`.
- The InsightFace model (about 275 MB) is downloaded on the first run of the `ai` container and stored in the `insightface-models` Docker volume. On a slow network this can take a long time, and the pipeline does not start until it finishes, so do not restart the container meanwhile. Do **not** use `docker compose down -v`, because it deletes this volume.
- The container reads only `data/settings.json` (not the `settings.json` in the project root), and it reads the camera source when it starts, so run `docker compose restart ai` after editing it.
- For a USB camera plugged into the server, uncomment the `devices:` lines in `docker-compose.yml`.
- On networks with a proxy, build with `docker compose build --build-arg HTTP_PROXY=http://PROXY:PORT --build-arg HTTPS_PROXY=http://PROXY:PORT`.

### Open the dashboard from another computer

Docker runs only on the server; other computers need nothing but a browser.

1. On the server, find its IP address: `hostname -I`
2. On any computer in the same network, open `http://SERVER-IP:5000` (not `0.0.0.0` or `localhost`, which only work on the server).
3. If it does not open, allow the port in the server firewall: `sudo ufw allow 5000/tcp`

The port mapping is the `ports:` line of the `dashboard` service in `docker-compose.yml`:

| Line | Result |
|---|---|
| `"5000:5000"` | Reachable at `http://SERVER-IP:5000` from the whole network |
| `"8080:5000"` | Reachable at `http://SERVER-IP:8080` |
| `"127.0.0.1:5000:5000"` | Reachable only on the server itself |

Keep the right-hand number at `5000`, because it must match the port in `dashboard.py`. The server IP may change on a DHCP network, so ask the network administrator for a reserved IP.

---

## Line Crossing Setup

These values are at the start of the main loop section in `Python_Project/main.py`:

| Setting | Options | Meaning |
|---|---|---|
| `LINE_ORIENTATION` | `"horizontal"` / `"vertical"` | Direction of the virtual line |
| `LINE_POSITION_RATIO` | `0.0` – `1.0` | Line position on screen (`0.5` = middle) |
| `ENTER_DIRECTION` | `"TOP_TO_BOTTOM"` / `"BOTTOM_TO_TOP"` (horizontal), `"LEFT_TO_RIGHT"` / `"RIGHT_TO_LEFT"` (vertical) | Direction that counts as ENTER; the opposite direction counts as EXIT |
| `TRACK_POINT` | `"center"` / `"head"` | `center` for a camera mounted above a door; `head` for testing with a laptop webcam close to the person |
| `LINE_DEADZONE` | pixels (default `30`) | The point must pass fully beyond this band (grey lines) to count, which prevents jitter |
| `EVENT_COOLDOWN_SEC` | seconds (default `2.5`) | Minimum time between two events of the same person |

Each person's label shows their current side: `[OUTSIDE]`, `[INSIDE]` or `[-]` (not yet decided). With Docker, rebuild the AI container after changing these values: `docker compose up -d --build ai`.

---

## Configuration (`settings.json`)

| Section | Key settings |
|---|---|
| `room` | Name, capacity, maximum occupancy, evacuation rate per minute |
| `camera` | Source, width, height, FPS |
| `ai` | Detection confidence, detection sensitivity, tracking buffer, face / body / ReID / pose similarity thresholds |
| `alerts` | Near- and over-capacity %, Raspberry Pi temperature limit, camera disconnect alert |
| `project` | Project start date (used for day-wise numbering) |
| `appearance` | Dark / light theme, refresh interval |

All settings can also be changed from the dashboard's settings page.

## Environment Variables (optional)

| Variable | Default | Purpose |
|---|---|---|
| `DASHBOARD_URL` | `http://127.0.0.1:5000` | Dashboard address (`http://dashboard:5000` in Docker Compose) |
| `DATA_DIR` | Project root folder | Shared folder for `settings.json`, the database and captured images (`/data` in Docker) |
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

- **"Dashboard not reachable" or Gateway Timeout (504):** start the dashboard first. On networks with a proxy (college / office), `main.py` already bypasses the proxy for dashboard requests. If the browser also shows a proxy error, add `127.0.0.1;localhost` to the proxy exceptions in Windows proxy settings.
- **"DIFFERENT databases" warning:** both programs must use the same project root folder, or the same `DATA_DIR`.
- **`Could not open camera source: 0` in Docker:** the server has no webcam. Set a real source (RTSP link or video file) in `data/settings.json`, then run `docker compose up -d ai`. Until then the `ai` container keeps restarting; stop it with `docker compose stop ai`.
- **KPIs stay at 0:** no line crossing has happened yet. Check the person's label and make sure the dot passes fully beyond both grey lines.
- **Dot does not cross a horizontal line:** when sitting close to the camera, the box fills the whole frame. Use `TRACK_POINT = "head"`, stand farther back, or use a vertical line for testing.
- **Hourly average looks like 0:** the average is time-weighted over the whole hour, so short visits give very small values. Check the peak line instead.
- **`permission denied` when running `docker`:** run `sudo usermod -aG docker $USER`, then log out and log in again.
- **Dashboard shows "camera disconnected":** it only means that no frame arrived from `main.py` for 5 seconds. Check `docker compose ps` and `docker compose logs --tail 40 ai`, and run `docker compose restart ai` after changing the source in `data/settings.json`.
- **`ai` container is Up but there is no video on the first start:** the InsightFace model is still downloading. Wait for `Face Recognition Model Loaded Successfully` in the logs.
- **Camera opens in VLC but not in Docker:** VLC may run on another computer. The server that runs Docker must also reach the camera, so test with `ping CAMERA-IP` from the server.
- **Dashboard does not open from another computer:** use `http://SERVER-IP:5000`, check that `docker compose ps` shows `0.0.0.0:5000->5000/tcp`, run `sudo ufw allow 5000/tcp`, and make sure both computers are on the same network. If a proxy error appears, add the server IP to the browser's proxy exceptions.

---

## Roadmap

- [x] Detection, tracking and ReID pipeline
- [x] OpenVINO-optimised YOLO inference
- [x] Face + body identity fusion with face veto
- [x] Entry/exit counting and occupancy analytics
- [x] Web dashboard with gallery, history and camera status
- [x] Cross-platform keyboard handling (Windows / Linux / Raspberry Pi)
- [x] Reliable dashboard connection (startup check, proxy bypass, auto-resend)
- [x] Configurable line orientation, ENTER direction and tracking point
- [x] Docker image and Docker Compose setup (dashboard + AI containers)
- [x] Verify the full pipeline in Docker with a live IP / 5G camera on the lab server
- [ ] Raspberry Pi health module (temperature, CPU, RAM logging)
- [x] Fully on-device deployment on Raspberry Pi
- [ ] Multi-camera identity management

---

## Privacy

This project processes images of people. Captured photos, embeddings and the database stay on the local device and are excluded from this repository via `.gitignore` and `.dockerignore`. Use it only where people have been informed and have given consent.

The dashboard has no login: anyone who can reach port 5000 can see the live video, the captured photos and the gallery, so keep it on a trusted network.

---

## Author

**Dharamveer** — B.Tech Electronics & Communication Engineering, IIIT Allahabad
GitHub: [dharamveer-ai](https://github.com/dharamveer-ai)
