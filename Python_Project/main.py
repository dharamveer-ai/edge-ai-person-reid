from ultralytics import YOLO
from insightface.app import FaceAnalysis

import cv2
import requests
import time
import numpy as np
import sqlite3
import json
import os
import sys
import signal
import yaml

from datetime import datetime, date

# Cross-platform non-blocking terminal keyboard support (Windows + Raspberry Pi / Linux)
try:
    import msvcrt
except ImportError:
    msvcrt = None

try:
    import select
    import termios
    import tty
except ImportError:
    select = None
    termios = None
    tty = None


# --------------------------------------------------
# CROSS-PLATFORM KEYBOARD READER & GRACEFUL SHUTDOWN
# --------------------------------------------------

class TerminalKeyReader:
    """Reads single keypresses on Windows (msvcrt) and Raspberry Pi/Linux (termios/select),
    while safely doing nothing inside non-interactive Docker containers."""

    def __init__(self):
        self.is_linux_tty = (
            msvcrt is None
            and select is not None
            and termios is not None
            and tty is not None
            and sys.stdin is not None
            and sys.stdin.isatty()
        )
        self.old_settings = None
        if self.is_linux_tty:
            try:
                self.old_settings = termios.tcgetattr(sys.stdin.fileno())
                tty.setcbreak(sys.stdin.fileno())
            except Exception:
                self.is_linux_tty = False

    def get_key(self):
        if msvcrt is not None and msvcrt.kbhit():
            return msvcrt.getch().decode("utf-8", errors="ignore").lower()

        if self.is_linux_tty:
            readable, _, _ = select.select([sys.stdin], [], [], 0)
            if readable:
                return sys.stdin.read(1).lower()

        return None

    def restore(self):
        if self.is_linux_tty and self.old_settings is not None:
            try:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.old_settings)
            except Exception:
                pass


stop_requested = False


def handle_shutdown_signal(signum, frame):
    global stop_requested
    print(f"\nReceived shutdown signal ({signum}). Stopping gracefully...")
    stop_requested = True


signal.signal(signal.SIGINT, handle_shutdown_signal)
signal.signal(signal.SIGTERM, handle_shutdown_signal)


# --------------------------------------------------
# PROJECT PATHS & DOCKER ENVIRONMENT CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

# Shared data folder (same folder the dashboard uses).
# Default: one folder above main.py (C_programming). In Docker you can set DATA_DIR=/data.
DATA_DIR = os.environ.get("DATA_DIR", ROOT_DIR)

SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")
DATABASE_PATH = os.path.join(DATA_DIR, "person_database.db")
CAPTURED_IMAGES_DIR = os.path.join(DATA_DIR, "captured_images")

print("MAIN SETTINGS FILE:", os.path.abspath(SETTINGS_FILE))
print("MAIN DATABASE PATH:", os.path.abspath(DATABASE_PATH))

TRACKER_CONFIG_PATH = os.path.join(BASE_DIR, "custom_bytetrack.yaml")
RUNTIME_TRACKER_PATH = os.path.join(BASE_DIR, "custom_bytetrack_runtime.yaml")

os.makedirs(CAPTURED_IMAGES_DIR, exist_ok=True)

# Set DASHBOARD_URL=http://dashboard:5000 in Docker; defaults to localhost on Pi/PC
DASHBOARD_URL = os.environ.get("DASHBOARD_URL", "http://127.0.0.1:5000").rstrip("/")

# Set HEADLESS=1 in Docker on 5G server; defaults to "0" (window shown) on local Pi/PC
HEADLESS_MODE = os.environ.get("HEADLESS", "0") == "1"


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

DEFAULT_SETTINGS = {
    "room": {
        "name": "Room 1",
        "capacity": 10,
        "max_occupancy": 10,
        "evacuation_rate_per_minute": 5
    },
    "camera": {
        "source": "0",
        "width": 1280,
        "height": 720,
        "fps": 30
    },
    "ai": {
        "confidence": 0.5,
        "detection_sensitivity": 0.5,
        "reid_similarity": 0.85,
        "pose_similarity": 0.98,
        "tracking_buffer": 90
    },
    "project": {
        "start_date": "2026-11-07"
    }
}


def load_project_settings():
    if not os.path.exists(SETTINGS_FILE):
        with open(SETTINGS_FILE, "w", encoding="utf-8") as file:
            json.dump(DEFAULT_SETTINGS, file, indent=4)
        return json.loads(json.dumps(DEFAULT_SETTINGS))

    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as file:
            saved_settings = json.load(file)

        current_settings = json.loads(json.dumps(DEFAULT_SETTINGS))

        for section, values in saved_settings.items():
            if section in current_settings and isinstance(values, dict):
                current_settings[section].update(values)

        return current_settings

    except (json.JSONDecodeError, OSError):
        print("WARNING: Could not read settings.json. Using default settings.")
        return json.loads(json.dumps(DEFAULT_SETTINGS))


settings = load_project_settings()
last_settings_reload = time.time()


# --------------------------------------------------
# CAMERA CONFIGURATION (LOW-LATENCY 5G STREAMING)
# --------------------------------------------------

def open_camera_stream(source, width, height, fps):
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    if isinstance(source, str):
        if source.lower().startswith("rtsp://"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        capture = cv2.VideoCapture(source)

    # 1-frame buffer prevents multi-second 5G stream lag
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)

    return capture


camera_source = settings["camera"]["source"]
cap = open_camera_stream(
    camera_source,
    settings["camera"]["width"],
    settings["camera"]["height"],
    settings["camera"]["fps"]
)

print("Actual Camera Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Actual Camera Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("Requested FPS:", settings["camera"]["fps"])
print("Actual FPS:", cap.get(cv2.CAP_PROP_FPS))

if not cap.isOpened():
    raise RuntimeError(f"Could not open camera source: {camera_source}")


# --------------------------------------------------
# YOLO MODEL
# --------------------------------------------------

MODEL_PATH = os.path.join(BASE_DIR, "yolo11n_openvino_model")
Model = YOLO(MODEL_PATH, task="detect")

REID_MODEL_PATH = os.path.join(BASE_DIR, "yolo11n.pt")
ReID_Model = YOLO(REID_MODEL_PATH)


# --------------------------------------------------
# FACE RECOGNITION MODEL
# --------------------------------------------------

Face_Model = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

Face_Model.prepare(
    ctx_id=-1,
    det_size=(640, 640)
)

print("Face Recognition Model Loaded Successfully")


# --------------------------------------------------
# TRACKER CONFIGURATION
# --------------------------------------------------

with open(TRACKER_CONFIG_PATH, "r", encoding="utf-8") as file:
    tracker_config = yaml.safe_load(file)

tracker_config["track_buffer"] = settings["ai"]["tracking_buffer"]

with open(RUNTIME_TRACKER_PATH, "w", encoding="utf-8") as file:
    yaml.safe_dump(tracker_config, file)

print("Tracking buffer:", settings["ai"]["tracking_buffer"])


# --------------------------------------------------
# DATABASE CONNECTION (WAL MODE FOR DOCKER CONCURRENCY)
# --------------------------------------------------

conn = sqlite3.connect(DATABASE_PATH, timeout=15, check_same_thread=False)
conn.execute("PRAGMA journal_mode=WAL;")
cursor = conn.cursor()

cursor.execute("""
    CREATE TABLE IF NOT EXISTS OccupancyHistory (
        ID INTEGER PRIMARY KEY AUTOINCREMENT,
        Occupancy INTEGER,
        Recorded_At TEXT
    )
""")

cursor.execute("""
    CREATE TABLE IF NOT EXISTS Events (
        Event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        Person_id INTEGER,
        Event_type TEXT,
        Event_time TEXT
    )
""")

cursor.execute("""
    CREATE TABLE IF NOT EXISTS Persons (
        Person_id INTEGER PRIMARY KEY,
        Reid_Embeddings TEXT,
        Face_Embeddings TEXT
    )
""")

conn.commit()


# --------------------------------------------------
# PROJECT STARTING DATE
# --------------------------------------------------

try:
    Project_Starting_Date = date.fromisoformat(settings["project"]["start_date"])
except (ValueError, TypeError):
    Project_Starting_Date = date(2026, 11, 7)

current_day = date.today()
day_number = (current_day - Project_Starting_Date).days + 1

if day_number < 1:
    raise ValueError("Project starting date cannot be in the future.")


# --------------------------------------------------
# CREATE DAY COLUMNS
# --------------------------------------------------

def create_day_column(day):
    cursor.execute("PRAGMA table_info(Persons)")
    data = cursor.fetchall()
    columns = [column[1] for column in data]

    Enter_Column = f"DAY{day}_Enter"
    Exit_Column = f"DAY{day}_Exit"

    if Enter_Column not in columns:
        cursor.execute(f"ALTER TABLE Persons ADD COLUMN {Enter_Column} TEXT")

    if Exit_Column not in columns:
        cursor.execute(f"ALTER TABLE Persons ADD COLUMN {Exit_Column} TEXT")

    conn.commit()


create_day_column(day_number)


# --------------------------------------------------
# GLOBAL VARIABLES
# --------------------------------------------------

gallery = {}
track_to_person = {}
next_person_id = 1

IN_COUNT = 0
OUT_COUNT = 0
INSIDE = 0

track_side = {}
track_last_seen = {}

pending_reid = {}
pending_events = {}

REID_CONFIRMATION_FRAMES = 5
REID_REQUIRED_VOTES = 3
REID_MIN_SIMILARITY = 0.85
REID_MIN_MARGIN = 0.02
REID_DIAGNOSTIC_MODE = False

STALE_TRACK_TIMEOUT_SEC = 1.5


# --------------------------------------------------
# FACE RECOGNITION VARIABLES
# --------------------------------------------------

face_gallery = {}
pending_face_embeddings = {}
face_saved_tracks = set()

FACE_MIN_DETECTION_SCORE = 0.65
FACE_MAX_EMBEDDINGS = 10
FACE_REQUIRED_SAMPLES = 2

FACE_MIN_SIMILARITY = 0.42
FACE_MIN_MARGIN = 0.05
FACE_DIFFERENT_PERSON_MAX = 0.35

FACE_CHECK_INTERVAL = 0.15
FACE_MAX_BODY_WAIT_FRAMES = 10

face_last_check = {}


# --------------------------------------------------
# DASHBOARD STREAM & TELEMETRY SYNC
# --------------------------------------------------

# One reusable connection: faster and fewer timeouts than a new connection per request
dashboard_session = requests.Session()
# IMPORTANT: Ignore HTTP_PROXY / HTTPS_PROXY settings of the computer.
# The dashboard runs on this machine, so requests must go DIRECTLY to it,
# not through the college/office proxy server.
dashboard_session.trust_env = False

last_dashboard_push = 0.0
last_stats_sent = None
last_stats_time = 0.0
last_dashboard_error_log = 0.0


def log_dashboard_error(message):
    """Print dashboard errors at most once every 5 seconds."""
    global last_dashboard_error_log
    now = time.time()
    if now - last_dashboard_error_log >= 5.0:
        last_dashboard_error_log = now
        print(f"WARNING: {message}")


def check_dashboard_connection():
    """Check that the dashboard is running and uses the same database."""
    print(f"Checking dashboard at {DASHBOARD_URL} ...")
    try:
        res = dashboard_session.get(f"{DASHBOARD_URL}/ping", timeout=2)
        info = res.json()
    except (requests.RequestException, ValueError) as err:
        print(f"WARNING: Dashboard not reachable ({err})")
        print("Start the dashboard first with: python dashboard.py")
        print("The program will keep running and connect when the dashboard starts.")
        return False

    main_db = os.path.normcase(os.path.abspath(DATABASE_PATH))
    dash_db = os.path.normcase(os.path.abspath(info.get("database", "")))

    print("Dashboard connected!")
    if main_db != dash_db:
        print("WARNING: Main program and dashboard use DIFFERENT databases!")
        print("  Main     :", main_db)
        print("  Dashboard:", dash_db)
    else:
        print("Both programs use the same database. Good.")
    return True


def send_stats_to_dashboard(force=False):
    global last_stats_sent
    global last_stats_time

    payload = {
        "occupancy": INSIDE,
        "entries": IN_COUNT,
        "exits": OUT_COUNT
    }
    now = time.time()

    # Send again every 2 seconds, so the dashboard recovers after a restart
    if not force and payload == last_stats_sent and now - last_stats_time < 2.0:
        return

    try:
        res = dashboard_session.post(
            f"{DASHBOARD_URL}/update_stats",
            json=payload,
            timeout=0.5
        )
        if res.status_code == 200:
            last_stats_sent = payload
            last_stats_time = now
        else:
            log_dashboard_error(f"Dashboard rejected stats ({res.status_code}): {res.text[:150]}")
    except requests.RequestException as err:
        log_dashboard_error(f"Cannot send stats to {DASHBOARD_URL} ({err})")


def push_to_dashboard(annotated_frame):
    global last_dashboard_push

    now = time.time()
    if now - last_dashboard_push < 0.08:
        return
    last_dashboard_push = now

    ok, buffer = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if ok:
        try:
            res = dashboard_session.post(
                f"{DASHBOARD_URL}/update_frame",
                data=buffer.tobytes(),
                headers={"Content-Type": "image/jpeg"},
                timeout=0.5
            )
            if res.status_code != 200:
                log_dashboard_error(f"Dashboard rejected frame ({res.status_code}): {res.text[:150]}")
        except requests.RequestException as err:
            log_dashboard_error(f"Cannot reach dashboard at {DASHBOARD_URL} ({err})")

    send_stats_to_dashboard()


check_dashboard_connection()


# --------------------------------------------------
# LOAD SETTINGS WHILE PROGRAM IS RUNNING
# --------------------------------------------------

confidence_threshold = settings["ai"]["confidence"]
person_similar_threshold = settings["ai"]["reid_similarity"]
pose_threshold = settings["ai"]["pose_similarity"]
detection_sensitivity = settings["ai"]["detection_sensitivity"]


def reload_settings():
    global settings
    global confidence_threshold
    global person_similar_threshold
    global pose_threshold
    global detection_sensitivity
    global last_settings_reload

    if time.time() - last_settings_reload < 1:
        return

    last_settings_reload = time.time()
    new_settings = load_project_settings()
    settings = new_settings

    confidence_threshold = settings["ai"]["confidence"]
    person_similar_threshold = settings["ai"]["reid_similarity"]
    pose_threshold = settings["ai"]["pose_similarity"]
    detection_sensitivity = settings["ai"]["detection_sensitivity"]


# --------------------------------------------------
# CLEANUP STALE TRACKS
# --------------------------------------------------

def cleanup_stale_tracks(now):
    stale_tracks = [
        tid for tid, last_seen in track_last_seen.items()
        if (now - last_seen) > STALE_TRACK_TIMEOUT_SEC
    ]
    for tid in stale_tracks:
        track_last_seen.pop(tid, None)
        track_to_person.pop(tid, None)
        track_side.pop(tid, None)
        pending_reid.pop(tid, None)
        pending_events.pop(tid, None)
        pending_face_embeddings.pop(tid, None)
        face_saved_tracks.discard(tid)
        face_last_check.pop(tid, None)


# --------------------------------------------------
# RESET DATABASE
# --------------------------------------------------

def reset_database():
    global next_person_id
    global IN_COUNT
    global OUT_COUNT
    global INSIDE

    cursor.execute("DROP TABLE IF EXISTS Persons")
    conn.commit()

    cursor.execute("""
        CREATE TABLE Persons (
            Person_id INTEGER PRIMARY KEY,
            Reid_Embeddings TEXT,
            Face_Embeddings TEXT
        )
    """)
    conn.commit()

    cursor.execute("DELETE FROM Events")
    cursor.execute("DELETE FROM OccupancyHistory")
    conn.commit()

    gallery.clear()
    track_to_person.clear()
    track_side.clear()
    track_last_seen.clear()
    pending_reid.clear()
    pending_events.clear()

    face_gallery.clear()
    pending_face_embeddings.clear()
    face_saved_tracks.clear()
    face_last_check.clear()

    next_person_id = 1
    create_day_column(day_number)

    IN_COUNT = 0
    OUT_COUNT = 0
    INSIDE = 0

    for file in os.listdir(CAPTURED_IMAGES_DIR):
        file_path = os.path.join(CAPTURED_IMAGES_DIR, file)
        if os.path.isfile(file_path):
            os.remove(file_path)

    send_stats_to_dashboard(force=True)
    print("DATABASE & CAPTURED IMAGES RESET COMPLETE")


# --------------------------------------------------
# SAVE EVENTS & OCCUPANCY HISTORY
# --------------------------------------------------

def save_event(person_id, event_type):
    event_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        """
        INSERT INTO Events (Person_id, Event_type, Event_time)
        VALUES (?, ?, ?)
        """,
        (person_id, event_type, event_time)
    )
    conn.commit()


def save_occupancy_history():
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        """
        INSERT INTO OccupancyHistory (Occupancy, Recorded_At)
        VALUES (?, ?)
        """,
        (INSIDE, current_time)
    )
    conn.commit()


def save_gallery_to_database(person_id):
    embeddings = [embedding.tolist() for embedding in gallery[person_id]]
    cursor.execute(
        """
        UPDATE Persons
        SET Reid_Embeddings = ?
        WHERE Person_id = ?
        """,
        (json.dumps(embeddings), person_id)
    )
    conn.commit()


def save_enter_time(person_id):
    current_time = datetime.now().strftime("%I:%M:%S %p")
    Enter_Column = f"DAY{day_number}_Enter"

    cursor.execute(
        f"SELECT {Enter_Column} FROM Persons WHERE Person_id = ?",
        (person_id,)
    )
    old_time = cursor.fetchone()[0]
    new_time = current_time if old_time is None else old_time + "," + current_time

    cursor.execute(
        f"UPDATE Persons SET {Enter_Column} = ? WHERE Person_id = ?",
        (new_time, person_id)
    )
    conn.commit()
    save_event(person_id, "ENTER")


def save_exit_time(person_id):
    current_time = datetime.now().strftime("%I:%M:%S %p")
    Exit_Column = f"DAY{day_number}_Exit"

    cursor.execute(
        f"SELECT {Exit_Column} FROM Persons WHERE Person_id = ?",
        (person_id,)
    )
    old_time = cursor.fetchone()[0]
    new_time = current_time if old_time is None else old_time + "," + current_time

    cursor.execute(
        f"UPDATE Persons SET {Exit_Column} = ? WHERE Person_id = ?",
        (new_time, person_id)
    )
    conn.commit()
    save_event(person_id, "EXIT")


# --------------------------------------------------
# COSINE SIMILARITY
# --------------------------------------------------

def cosine_similarity(embedding_a, embedding_b):
    if embedding_a.shape != embedding_b.shape:
        return None

    denominator = np.linalg.norm(embedding_a) * np.linalg.norm(embedding_b)
    if denominator == 0:
        return None

    return float(np.dot(embedding_a, embedding_b) / denominator)


# --------------------------------------------------
# FACE EMBEDDING EXTRACTION & MATCHING
# --------------------------------------------------

def extract_face_embedding(person_crop):
    faces = Face_Model.get(person_crop)
    if not faces:
        return None

    face = max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
    )

    if face.det_score < FACE_MIN_DETECTION_SCORE:
        return None

    x1, y1, x2, y2 = map(int, face.bbox)
    if (x2 - x1) < 36 or (y2 - y1) < 36:
        return None

    embedding = face.normed_embedding
    if embedding is None or embedding.shape != (512,):
        return None

    return embedding.astype(np.float32).copy()


def save_face_embeddings_to_database(person_id, embeddings):
    global face_gallery

    if len(embeddings) < FACE_REQUIRED_SAMPLES:
        return False

    combined_embedding = np.mean(np.array(embeddings), axis=0)
    norm = np.linalg.norm(combined_embedding)
    if norm == 0:
        return False

    combined_embedding = combined_embedding / norm

    cursor.execute(
        "SELECT Face_Embeddings FROM Persons WHERE Person_id = ?",
        (person_id,)
    )
    result = cursor.fetchone()
    if result is None:
        return False

    try:
        stored_embeddings = json.loads(result[0])
    except (json.JSONDecodeError, TypeError):
        stored_embeddings = []

    stored_embeddings = [
        emb for emb in stored_embeddings
        if isinstance(emb, list) and len(emb) == 512
    ]

    stored_embeddings.append(combined_embedding.tolist())
    stored_embeddings = stored_embeddings[-FACE_MAX_EMBEDDINGS:]

    cursor.execute(
        "UPDATE Persons SET Face_Embeddings = ? WHERE Person_id = ?",
        (json.dumps(stored_embeddings), person_id)
    )
    conn.commit()

    face_gallery[person_id] = [
        np.array(emb, dtype=np.float32) for emb in stored_embeddings
    ]

    print(f"Face embedding saved for Person ID {person_id}")
    return True


def match_face_identity(embeddings, active_person_ids):
    if len(embeddings) < FACE_REQUIRED_SAMPLES:
        return None, -1.0, None

    current_embedding = np.mean(np.asarray(embeddings, dtype=np.float32), axis=0)
    norm = np.linalg.norm(current_embedding)
    if norm == 0:
        return None, -1.0, None

    current_embedding = current_embedding / norm
    person_scores = {}

    for person_id, stored_embeddings in face_gallery.items():
        if person_id in active_person_ids:
            continue

        scores = [
            sim for sim in (
                cosine_similarity(current_embedding, stored_emb)
                for stored_emb in stored_embeddings
            )
            if sim is not None
        ]

        if scores:
            person_scores[person_id] = max(scores)

    if not person_scores:
        return None, -1.0, None

    ranked_people = sorted(person_scores.items(), key=lambda item: item[1], reverse=True)
    best_person_id, best_similarity = ranked_people[0]
    second_best_similarity = ranked_people[1][1] if len(ranked_people) > 1 else None
    margin = (best_similarity - second_best_similarity) if second_best_similarity is not None else None

    print(
        f"Face Match: Person {best_person_id}, "
        f"Similarity={best_similarity:.4f}, "
        f"Margin={margin if margin is not None else 'N/A'}"
    )

    similarity_pass = best_similarity >= FACE_MIN_SIMILARITY
    margin_pass = margin is None or margin >= FACE_MIN_MARGIN

    if similarity_pass and margin_pass:
        return best_person_id, best_similarity, margin

    return None, best_similarity, margin


def face_similarity_to_person(face_samples, person_id):
    stored = face_gallery.get(person_id, [])
    if len(face_samples) < FACE_REQUIRED_SAMPLES or not stored:
        return None

    current = np.mean(np.asarray(face_samples, dtype=np.float32), axis=0)
    norm = np.linalg.norm(current)
    if norm == 0:
        return None

    current = current / norm
    similarities = [
        val for val in (cosine_similarity(current, stored_emb) for stored_emb in stored)
        if val is not None
    ]
    return max(similarities) if similarities else None


def save_pending_face_embeddings(track_id, person_id):
    if track_id in face_saved_tracks:
        return

    embeddings = pending_face_embeddings.get(track_id, [])
    if len(embeddings) >= FACE_REQUIRED_SAMPLES:
        existing_faces = face_gallery.get(person_id, [])

        if existing_faces:
            current_embedding = np.mean(np.asarray(embeddings, dtype=np.float32), axis=0)
            norm = np.linalg.norm(current_embedding)
            if norm == 0:
                return

            current_embedding = current_embedding / norm
            similarities = [
                val for val in (cosine_similarity(current_embedding, old_emb) for old_emb in existing_faces)
                if val is not None
            ]
            best_similarity = max(similarities, default=-1.0)

            if best_similarity < FACE_MIN_SIMILARITY:
                print(
                    f"Face template NOT saved for Person {person_id}. "
                    f"Similarity too low: {best_similarity:.4f}"
                )
                face_saved_tracks.add(track_id)
                pending_face_embeddings.pop(track_id, None)
                return

        saved = save_face_embeddings_to_database(person_id, embeddings)
        if saved:
            pending_face_embeddings.pop(track_id, None)
            face_saved_tracks.add(track_id)


# --------------------------------------------------
# PERSON RE-IDENTIFICATION
# --------------------------------------------------

def create_new_person(embeddings, track_id, status):
    global next_person_id

    person_id = next_person_id
    next_person_id += 1
    gallery[person_id] = list(embeddings)

    cursor.execute(
        """
        INSERT INTO Persons (Person_id, Reid_Embeddings, Face_Embeddings)
        VALUES (?, ?, ?)
        """,
        (person_id, "[]", "[]")
    )

    save_gallery_to_database(person_id)
    track_to_person[track_id] = person_id
    return person_id, status


def reid_run(person_crop, track_id, currently_visible_tracks):
    if track_id in track_to_person:
        return track_to_person[track_id], "SAME PERSON"

    embedding = ReID_Model.embed(person_crop)[0].cpu().numpy()

    samples = pending_reid.setdefault(track_id, [])
    samples.append(embedding)

    if len(samples) > FACE_MAX_BODY_WAIT_FRAMES:
        del samples[:-FACE_MAX_BODY_WAIT_FRAMES]

    if len(samples) < REID_CONFIRMATION_FRAMES:
        return None, f"VERIFYING {len(samples)}/{REID_CONFIRMATION_FRAMES}"

    face_samples = pending_face_embeddings.get(track_id, [])

    if 0 < len(face_samples) < FACE_REQUIRED_SAMPLES and len(samples) < FACE_MAX_BODY_WAIT_FRAMES:
        return None, f"WAITING FOR FACE {len(face_samples)}/{FACE_REQUIRED_SAMPLES}"

    body_samples = samples[-REID_CONFIRMATION_FRAMES:]
    pending_reid.pop(track_id, None)

    if len(gallery) == 0:
        print("\n" + "=" * 55)
        print("NO STORED IDENTITIES FOUND - REGISTERING FIRST PERSON")
        print("=" * 55)
        result = create_new_person(body_samples, track_id, "NEW PERSON - VERIFIED")
        print(f"Person ID {result[0]} CREATED SUCCESSFULLY")
        print("=" * 55 + "\n")
        return result

    active_person_ids = {
        pid for tid, pid in track_to_person.items()
        if tid in currently_visible_tracks and tid != track_id
    }
    frame_votes = []

    print("\n" + "=" * 55)
    print(f"REID DIAGNOSTIC - TRACK ID: {track_id}")
    print("=" * 55)

    for frame_number, sample in enumerate(body_samples, start=1):
        best_person_id = None
        best_similarity = -1.0
        second_best_similarity = -1.0

        for old_person_id, old_embeddings in gallery.items():
            if old_person_id in active_person_ids:
                continue

            stored_scores = [
                sim for sim in (cosine_similarity(sample, old_emb) for old_emb in old_embeddings)
                if sim is not None
            ]
            person_similarity = max(stored_scores, default=-1.0)

            if person_similarity > best_similarity:
                second_best_similarity = best_similarity
                best_similarity = person_similarity
                best_person_id = old_person_id
            elif person_similarity > second_best_similarity:
                second_best_similarity = person_similarity

        if best_person_id is None:
            continue

        margin = (best_similarity - second_best_similarity) if second_best_similarity >= 0 else None
        similarity_pass = best_similarity >= REID_MIN_SIMILARITY
        margin_pass = margin is None or margin >= REID_MIN_MARGIN

        print(
            f"Frame {frame_number}: Person={best_person_id}, "
            f"Similarity={best_similarity:.5f}, "
            f"Margin={margin if margin is not None else 'N/A'}"
        )

        if similarity_pass and margin_pass:
            frame_votes.append(best_person_id)

    vote_counts = {}
    for voted_person_id in frame_votes:
        vote_counts[voted_person_id] = vote_counts.get(voted_person_id, 0) + 1

    body_person_id = None
    if vote_counts:
        body_person_id = max(vote_counts, key=vote_counts.get)
        body_votes = vote_counts[body_person_id]
        print(f"Body Re-ID candidate: Person {body_person_id}, {body_votes}/{REID_CONFIRMATION_FRAMES} votes")
        if body_votes < REID_REQUIRED_VOTES:
            body_person_id = None
    else:
        print("Body Re-ID: No reliable candidate.")

    face_person_id, face_similarity, face_margin = match_face_identity(face_samples, active_person_ids)

    if body_person_id is not None and face_person_id is None:
        face_sim = face_similarity_to_person(face_samples, body_person_id)
        if face_sim is not None and face_sim < FACE_DIFFERENT_PERSON_MAX:
            print(f"Body matched Person {body_person_id} but face disagrees ({face_sim:.3f}). Body match rejected.")
            body_person_id = None

    if body_person_id is not None and face_person_id is not None and body_person_id != face_person_id:
        print("IDENTITY CONFLICT: Body Re-ID and Face Recognition identified different people. Assignment rejected.")
        return None, "IDENTITY CONFLICT - VERIFY AGAIN"

    if face_person_id is not None:
        person_id = face_person_id
        if body_person_id == person_id:
            gallery[person_id].extend(body_samples[-2:])
            gallery[person_id] = gallery[person_id][-15:]
            save_gallery_to_database(person_id)
            track_to_person[track_id] = person_id
            print(f"Person {person_id} verified by BOTH face and body.")
            return person_id, "FACE + BODY VERIFIED"

        track_to_person[track_id] = person_id
        print(f"Person {person_id} verified by FACE recognition.")
        return person_id, "FACE VERIFIED"

    if body_person_id is not None:
        person_id = body_person_id
        track_to_person[track_id] = person_id
        print(f"Person {person_id} verified by BODY Re-ID.")
        return person_id, "BODY RE-ID VERIFIED"

    print("\nFINAL RESULT: NO RELIABLE MATCH")
    if REID_DIAGNOSTIC_MODE:
        print("No new Person ID will be created in diagnostic mode.")
        return None, "NO MATCH - DIAGNOSTIC"

    print("Creating a NEW Person ID.")
    return create_new_person(body_samples, track_id, "NEW PERSON - VERIFIED")


# --------------------------------------------------
# PROCESS PENDING EVENTS
# --------------------------------------------------

def process_pending_events(track_id, person_id):
    global IN_COUNT
    global OUT_COUNT
    global INSIDE

    events = pending_events.pop(track_id, [])

    for event_type, event_image in events:
        if event_type == "ENTER":
            IN_COUNT += 1
            INSIDE += 1
            save_occupancy_history()
            save_enter_time(person_id)
            send_stats_to_dashboard(force=True)
            print(f"CONFIRMED PERSON ENTER (ID {person_id}) | IN = {IN_COUNT} | OUT = {OUT_COUNT} | INSIDE = {INSIDE}")

            if event_image is not None:
                current_time = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                image_path = os.path.join(
                    CAPTURED_IMAGES_DIR,
                    f"Person_{person_id}_ENTER_{current_time}.jpg"
                )
                cv2.imwrite(image_path, event_image)

        elif event_type == "EXIT":
            OUT_COUNT += 1
            INSIDE = max(0, INSIDE - 1)  # never below 0
            save_occupancy_history()
            save_exit_time(person_id)
            send_stats_to_dashboard(force=True)
            print(f"CONFIRMED PERSON EXIT (ID {person_id}) | IN = {IN_COUNT} | OUT = {OUT_COUNT} | INSIDE = {INSIDE}")


# --------------------------------------------------
# LOAD BODY AND FACE EMBEDDINGS FROM DATABASE
# --------------------------------------------------

def load_gallery_from_database():
    global next_person_id

    cursor.execute("SELECT Person_id, Reid_Embeddings, Face_Embeddings FROM Persons")
    data = cursor.fetchall()

    for Person_id, Embeddings, Face_Embeddings in data:
        try:
            Embeddings = json.loads(Embeddings)
        except (json.JSONDecodeError, TypeError):
            Embeddings = []

        gallery[Person_id] = [
            np.array(embedding, dtype=np.float32)
            for embedding in Embeddings
            if isinstance(embedding, list)
        ]

        try:
            Face_Embeddings = json.loads(Face_Embeddings)
        except (json.JSONDecodeError, TypeError):
            Face_Embeddings = []

        face_gallery[Person_id] = [
            np.array(embedding, dtype=np.float32)
            for embedding in Face_Embeddings
            if isinstance(embedding, list) and len(embedding) == 512
        ]

        if Person_id >= next_person_id:
            next_person_id = Person_id + 1

    print(f"Loaded {len(gallery)} stored identities from database. Next Person ID: {next_person_id}")


load_gallery_from_database()
send_stats_to_dashboard(force=True)


# --------------------------------------------------
# MAIN TRACKING & RE-ID LOOP (LINE-CROSSING ENTER / EXIT)
# --------------------------------------------------

# ---- LINE SETUP (change these values if needed) ----
# "horizontal" = line goes left-to-right (camera above a door, people move TOP <-> BOTTOM)
# "vertical"   = line goes top-to-bottom (people walk LEFT <-> RIGHT)
LINE_ORIENTATION = "horizontal"
LINE_POSITION_RATIO = 0.5   # 0.5 = line in the middle of the screen

# Direction that counts as ENTER (the opposite direction counts as EXIT):
#   horizontal line: "TOP_TO_BOTTOM" or "BOTTOM_TO_TOP"
#   vertical line  : "LEFT_TO_RIGHT" or "RIGHT_TO_LEFT"
ENTER_DIRECTION = "TOP_TO_BOTTOM"

# Which point of the person is checked against the line:
# "center" = middle of the green box (best for real door camera)
# "head"   = top of the green box (best for testing with a laptop webcam close to you)
TRACK_POINT = "head"
LINE_DEADZONE = 30          # Pixels above/below line to prevent jitter crossing
EVENT_COOLDOWN_SEC = 2.5    # Minimum seconds between ENTER/EXIT events per person
person_last_event_time = {}

# True  = moving toward the BOTTOM / RIGHT side is ENTER
# False = moving toward the TOP / LEFT side is ENTER
ENTER_TOWARD_HIGH_SIDE = ENTER_DIRECTION in ("TOP_TO_BOTTOM", "LEFT_TO_RIGHT")

if ENTER_DIRECTION not in ("TOP_TO_BOTTOM", "BOTTOM_TO_TOP", "LEFT_TO_RIGHT", "RIGHT_TO_LEFT"):
    raise ValueError(
        "ENTER_DIRECTION must be TOP_TO_BOTTOM, BOTTOM_TO_TOP, LEFT_TO_RIGHT or RIGHT_TO_LEFT"
    )

print(f"Line: {LINE_ORIENTATION} | ENTER direction: {ENTER_DIRECTION} | Track point: {TRACK_POINT}")

key_reader = TerminalKeyReader()
print(f"Streaming to dashboard at {DASHBOARD_URL} | Headless={HEADLESS_MODE}")
print("Starting real-time 5G person tracking and Re-ID pipeline... (Press 'r' to reset, 'q' to quit)")

try:
    while not stop_requested:
        reload_settings()
        now = time.time()
        cleanup_stale_tracks(now)

        key = key_reader.get_key()
        if key == "r":
            print("Reset key pressed. Resetting database...")
            reset_database()
            person_last_event_time.clear()
        elif key == "q":
            print("Quit key pressed. Shutting down...")
            break

        ret, frame = cap.read()

        if not ret or frame is None:
            print("WARNING: 5G camera stream interrupted. Reconnecting in 2 seconds...")
            cap.release()
            time.sleep(2)
            cap = open_camera_stream(
                settings["camera"]["source"],
                settings["camera"]["width"],
                settings["camera"]["height"],
                settings["camera"]["fps"]
            )
            continue

        frame_height, frame_width = frame.shape[:2]
        annotated_frame = frame.copy()

        if LINE_ORIENTATION == "vertical":
            line_pos = int(frame_width * LINE_POSITION_RATIO)
            low_name, high_name = "LEFT", "RIGHT"
            line_points = lambda p: ((p, 0), (p, frame_height))
        else:
            line_pos = int(frame_height * LINE_POSITION_RATIO)
            low_name, high_name = "TOP", "BOTTOM"
            line_points = lambda p: ((0, p), (frame_width, p))

        # Which side is OUTSIDE and which is INSIDE depends on ENTER_DIRECTION
        if ENTER_TOWARD_HIGH_SIDE:
            outside_name, inside_name = low_name, high_name
            low_zone, high_zone = "OUTSIDE", "INSIDE"
        else:
            outside_name, inside_name = high_name, low_name
            low_zone, high_zone = "INSIDE", "OUTSIDE"

        # Draw virtual threshold line and hysteresis buffer lines
        cv2.line(annotated_frame, *line_points(line_pos), (255, 255, 0), 2)
        cv2.line(annotated_frame, *line_points(line_pos - LINE_DEADZONE), (100, 100, 100), 1)
        cv2.line(annotated_frame, *line_points(line_pos + LINE_DEADZONE), (100, 100, 100), 1)
        cv2.putText(annotated_frame, f"OUTSIDE ({outside_name})", (10, frame_height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(annotated_frame, f"INSIDE ({inside_name})", (10, frame_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        results = Model.track(
            frame,
            persist=True,
            classes=[0],
            conf=confidence_threshold,
            tracker=RUNTIME_TRACKER_PATH,
            verbose=False
        )

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            currently_visible_tracks = set(track_ids)

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame_width, x2), min(frame_height, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                person_crop = frame[y1:y2, x1:x2]

                # Center spot (dot) of the detected person
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                track_last_seen[track_id] = now

                # 1. Extract face embedding continuously until saved
                if track_id not in face_saved_tracks:
                    if now - face_last_check.get(track_id, 0.0) >= FACE_CHECK_INTERVAL:
                        face_last_check[track_id] = now
                        face_emb = extract_face_embedding(person_crop)
                        if face_emb is not None:
                            pending_face_embeddings.setdefault(track_id, []).append(face_emb)

                # 2. Identify person (Face + Body Re-ID)
                person_id, status_label = reid_run(person_crop, track_id, currently_visible_tracks)

                if person_id is not None:
                    save_pending_face_embeddings(track_id, person_id)
                    process_pending_events(track_id, person_id)

                # 3. Line-crossing check
                #    OUTSIDE side -> INSIDE side = ENTER, INSIDE side -> OUTSIDE side = EXIT
                if LINE_ORIENTATION == "vertical":
                    point = center_x
                    dot_x, dot_y = center_x, center_y
                elif TRACK_POINT == "head":
                    point = y1 + 15
                    dot_x, dot_y = center_x, y1 + 15
                else:
                    point = center_y
                    dot_x, dot_y = center_x, center_y

                if point < (line_pos - LINE_DEADZONE):
                    current_zone = low_zone
                elif point > (line_pos + LINE_DEADZONE):
                    current_zone = high_zone
                else:
                    current_zone = None

                if current_zone is not None:
                    previous_zone = track_side.get(track_id)
                    track_side[track_id] = current_zone

                    if previous_zone is not None and previous_zone != current_zone:
                        event_type = "ENTER" if current_zone == "INSIDE" else "EXIT"
                        event_crop = person_crop.copy() if event_type == "ENTER" else None

                        if person_id is not None:
                            last_evt = person_last_event_time.get(person_id, 0.0)
                            if (now - last_evt) >= EVENT_COOLDOWN_SEC:
                                person_last_event_time[person_id] = now
                                pending_events.setdefault(track_id, []).append((event_type, event_crop))
                                process_pending_events(track_id, person_id)
                            else:
                                # Too soon after the last event: do not count it yet.
                                # Keep the old side, so it is counted once the cooldown ends
                                # (prevents the label saying INSIDE while the count says 0).
                                track_side[track_id] = previous_zone
                        else:
                            print(f"LINE CROSSED by Track {track_id} ({event_type}). Waiting for person ID...")
                            pending_events.setdefault(track_id, []).append((event_type, event_crop))

                # Draw bounding box and prominent tracking dot (spot)
                box_color = (0, 255, 0) if person_id is not None else (0, 165, 255)
                dot_color = (0, 0, 255) if point >= line_pos else (255, 0, 255)

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.circle(annotated_frame, (dot_x, dot_y), 7, dot_color, -1)
                cv2.circle(annotated_frame, (dot_x, dot_y), 9, (255, 255, 255), 2)

                zone_text = track_side.get(track_id, "-")
                label = f"ID {person_id} ({status_label}) [{zone_text}]" if person_id is not None else f"Track {track_id}: {status_label} [{zone_text}]"
                cv2.putText(annotated_frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

        cv2.putText(
            annotated_frame,
            f"IN: {IN_COUNT}  OUT: {OUT_COUNT}  INSIDE: {INSIDE}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

        # Push live annotated frame and occupancy telemetry to Flask dashboard
        push_to_dashboard(annotated_frame)

        if not HEADLESS_MODE:
            cv2.imshow("5G Edge Person Re-ID", annotated_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                reset_database()
                person_last_event_time.clear()

finally:
    key_reader.restore()
    cap.release()
    if not HEADLESS_MODE:
        cv2.destroyAllWindows()
    dashboard_session.close()
    conn.close()
    print("Clean shutdown complete.")