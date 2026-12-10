from ultralytics import YOLO
from insightface.app import FaceAnalysis

import cv2
import msvcrt
import requests
import time
import numpy as np
import sqlite3
import json
import os
import yaml

from datetime import datetime, date


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SETTINGS_FILE = os.path.join(
    os.path.dirname(BASE_DIR),
    "settings.json"
)

DATABASE_PATH = os.path.join(
    os.path.dirname(BASE_DIR),
    "person_database.db"
)
print("PRACTICE2 DATABASE PATH:", os.path.abspath(DATABASE_PATH))

CAPTURED_IMAGES_DIR = os.path.join(
    os.path.dirname(BASE_DIR),
    "captured_images"
)

TRACKER_CONFIG_PATH = os.path.join(
    BASE_DIR,
    "custom_bytetrack.yaml"
)

RUNTIME_TRACKER_PATH = os.path.join(
    BASE_DIR,
    "custom_bytetrack_runtime.yaml"
)

os.makedirs(CAPTURED_IMAGES_DIR, exist_ok=True)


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
        "reid_similarity": 0.8,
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

        current_settings = json.loads(
            json.dumps(DEFAULT_SETTINGS)
        )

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
# CAMERA CONFIGURATION
# --------------------------------------------------

camera_source = settings["camera"]["source"]

if isinstance(camera_source, str) and camera_source.isdigit():
    camera_source = int(camera_source)

cap = cv2.VideoCapture(camera_source)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    settings["camera"]["width"]
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    settings["camera"]["height"]
)

cap.set(
    cv2.CAP_PROP_FPS,
    settings["camera"]["fps"]
)

print("Actual Camera Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Actual Camera Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Requested FPS:", settings["camera"]["fps"])
print("Actual FPS:", cap.get(cv2.CAP_PROP_FPS))

if not cap.isOpened():
    raise RuntimeError(
        f"Could not open camera source: {camera_source}"
    )


# --------------------------------------------------
# YOLO MODEL
# --------------------------------------------------

MODEL_PATH = os.path.join(BASE_DIR, "yolo11n_openvino_model")
Model = YOLO(MODEL_PATH)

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

print(
    "Tracking buffer:",
    settings["ai"]["tracking_buffer"]
)


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

conn = sqlite3.connect(DATABASE_PATH)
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

    Project_Starting_Date = date.fromisoformat(
        settings["project"]["start_date"]
    )

except (ValueError, TypeError):

    Project_Starting_Date = date(2026, 11, 7)

current_day = date.today()

day_number = (
    current_day - Project_Starting_Date
).days + 1

if day_number < 1:
    raise ValueError(
        "Project starting date cannot be in the future."
    )


# --------------------------------------------------
# CREATE DAY COLUMNS
# --------------------------------------------------

def create_day_column(day):

    cursor.execute("PRAGMA table_info(Persons)")
    data = cursor.fetchall()

    columns = []

    for column in data:
        columns.append(column[1])

    Enter_Column = f"DAY{day}_Enter"
    Exit_Column = f"DAY{day}_Exit"

    if Enter_Column not in columns:

        cursor.execute(
            f"ALTER TABLE Persons ADD COLUMN {Enter_Column} TEXT"
        )

    if Exit_Column not in columns:

        cursor.execute(
            f"ALTER TABLE Persons ADD COLUMN {Exit_Column} TEXT"
        )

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
REID_REQUIRED_VOTES = 4

REID_MIN_SIMILARITY = 0.985
REID_MIN_MARGIN = 0.02

# CHANGED: False so a genuinely new person can get a new Person ID.
REID_DIAGNOSTIC_MODE = False


# --------------------------------------------------
# FACE RECOGNITION VARIABLES
# --------------------------------------------------

face_gallery = {}

pending_face_embeddings = {}

face_saved_tracks = set()

FACE_MIN_DETECTION_SCORE = 0.70

FACE_MAX_EMBEDDINGS = 10

FACE_REQUIRED_SAMPLES = 3

# CHANGED: ArcFace (buffalo_l) same-person scores are typically 0.4 - 0.8,
# different people are typically below 0.3. Calibrate on your own camera data.
FACE_MIN_SIMILARITY = 0.45
FACE_MIN_MARGIN = 0.05

# NEW: if a body match is found but the face similarity to that person is
# below this value, the faces clearly differ and the body match is rejected.
FACE_DIFFERENT_PERSON_MAX = 0.45

FACE_CHECK_INTERVAL = 0.20
FACE_MAX_BODY_WAIT_FRAMES = 10

face_last_check = {}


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

        file_path = os.path.join(
            CAPTURED_IMAGES_DIR,
            file
        )

        if os.path.isfile(file_path):
            os.remove(file_path)

    cursor.execute("SELECT * FROM Persons")

    print(cursor.fetchall())

    print("ALL CAPTURED IMAGES DELETED")


# --------------------------------------------------
# SAVE EVENTS
# --------------------------------------------------

def save_event(person_id, event_type):

    event_time = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    cursor.execute(
        """
        INSERT INTO Events (Person_id, Event_type, Event_time)
        VALUES (?, ?, ?)
        """,
        (person_id, event_type, event_time)
    )

    conn.commit()


# --------------------------------------------------
# SAVE OCCUPANCY HISTORY
# --------------------------------------------------

def save_occupancy_history():

    current_time = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    cursor.execute(
        """
        INSERT INTO OccupancyHistory (Occupancy, Recorded_At)
        VALUES (?, ?)
        """,
        (INSIDE, current_time)
    )

    conn.commit()


# --------------------------------------------------
# SAVE RE-ID GALLERY TO DATABASE
# --------------------------------------------------

def save_gallery_to_database(person_id):

    embeddings = [
        embedding.tolist()
        for embedding in gallery[person_id]
    ]

    embeddings = json.dumps(embeddings)

    cursor.execute(
        """
        UPDATE Persons
        SET Reid_Embeddings = ?
        WHERE Person_id = ?
        """,
        (embeddings, person_id)
    )

    conn.commit()


# --------------------------------------------------
# SAVE ENTRY TIME
# --------------------------------------------------

def save_enter_time(person_id):

    current_time = datetime.now().strftime(
        "%I:%M:%S %p"
    )

    Enter_Column = f"DAY{day_number}_Enter"

    cursor.execute(
        f"""
        SELECT {Enter_Column}
        FROM Persons
        WHERE Person_id = ?
        """,
        (person_id,)
    )

    old_time = cursor.fetchone()[0]

    if old_time is None:
        new_time = current_time

    else:
        new_time = old_time + "," + current_time

    cursor.execute(
        f"""
        UPDATE Persons
        SET {Enter_Column} = ?
        WHERE Person_id = ?
        """,
        (new_time, person_id)
    )

    conn.commit()

    save_event(person_id, "ENTER")


# --------------------------------------------------
# SAVE EXIT TIME
# --------------------------------------------------

def save_exit_time(person_id):

    current_time = datetime.now().strftime(
        "%I:%M:%S %p"
    )

    Exit_Column = f"DAY{day_number}_Exit"

    cursor.execute(
        f"""
        SELECT {Exit_Column}
        FROM Persons
        WHERE Person_id = ?
        """,
        (person_id,)
    )

    old_time = cursor.fetchone()[0]

    if old_time is None:
        new_time = current_time

    else:
        new_time = old_time + "," + current_time

    cursor.execute(
        f"""
        UPDATE Persons
        SET {Exit_Column} = ?
        WHERE Person_id = ?
        """,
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

    denominator = (
        np.linalg.norm(embedding_a) *
        np.linalg.norm(embedding_b)
    )

    if denominator == 0:
        return None

    return float(
        np.dot(embedding_a, embedding_b) / denominator
    )


# --------------------------------------------------
# FACE EMBEDDING EXTRACTION
# --------------------------------------------------

def extract_face_embedding(person_crop):

    faces = Face_Model.get(person_crop)

    if not faces:
        return None

    # Select the largest detected face
    face = max(
        faces,
        key=lambda f: (
            (f.bbox[2] - f.bbox[0]) *
            (f.bbox[3] - f.bbox[1])
        )
    )

    if face.det_score < FACE_MIN_DETECTION_SCORE:
        return None

    x1, y1, x2, y2 = map(int, face.bbox)

    face_width = x2 - x1
    face_height = y2 - y1

    if face_width < 40 or face_height < 40:
        return None

    embedding = face.normed_embedding

    if embedding is None or embedding.shape != (512,):
        return None

    return embedding.astype(np.float32).copy()


# --------------------------------------------------
# SAVE FACE EMBEDDINGS TO DATABASE
# --------------------------------------------------

def save_face_embeddings_to_database(person_id, embeddings):

    global face_gallery

    if len(embeddings) < FACE_REQUIRED_SAMPLES:
        return False

    combined_embedding = np.mean(
        np.array(embeddings),
        axis=0
    )

    norm = np.linalg.norm(combined_embedding)

    if norm == 0:
        return False

    combined_embedding = combined_embedding / norm

    cursor.execute(
        """
        SELECT Face_Embeddings
        FROM Persons
        WHERE Person_id = ?
        """,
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
        embedding
        for embedding in stored_embeddings
        if isinstance(embedding, list)
        and len(embedding) == 512
    ]

    stored_embeddings.append(
        combined_embedding.tolist()
    )

    stored_embeddings = stored_embeddings[-FACE_MAX_EMBEDDINGS:]

    cursor.execute(
        """
        UPDATE Persons
        SET Face_Embeddings = ?
        WHERE Person_id = ?
        """,
        (
            json.dumps(stored_embeddings),
            person_id
        )
    )

    conn.commit()

    face_gallery[person_id] = [
        np.array(embedding, dtype=np.float32)
        for embedding in stored_embeddings
    ]

    print(
        f"Face embedding saved for Person ID {person_id}"
    )

    return True


# --------------------------------------------------
# FACE IDENTITY MATCHING
# --------------------------------------------------

def match_face_identity(embeddings, active_person_ids):

    if len(embeddings) < FACE_REQUIRED_SAMPLES:
        return None, -1.0, None

    current_embedding = np.mean(
        np.asarray(embeddings, dtype=np.float32),
        axis=0
    )

    norm = np.linalg.norm(current_embedding)

    if norm == 0:
        return None, -1.0, None

    current_embedding = current_embedding / norm

    person_scores = {}

    for person_id, stored_embeddings in face_gallery.items():

        if person_id in active_person_ids:
            continue

        scores = []

        for stored_embedding in stored_embeddings:

            similarity = cosine_similarity(
                current_embedding,
                stored_embedding
            )

            if similarity is not None:
                scores.append(similarity)

        if scores:
            person_scores[person_id] = max(scores)

    if not person_scores:
        return None, -1.0, None

    ranked_people = sorted(
        person_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    best_person_id, best_similarity = ranked_people[0]

    second_best_similarity = (
        ranked_people[1][1]
        if len(ranked_people) > 1
        else None
    )

    margin = (
        best_similarity - second_best_similarity
        if second_best_similarity is not None
        else None
    )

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


# --------------------------------------------------
# FACE SIMILARITY TO ONE SPECIFIC PERSON (FACE VETO)
# --------------------------------------------------

def face_similarity_to_person(face_samples, person_id):
    """
    Returns the best face similarity between the current track's face
    samples and the stored face templates of person_id.
    Returns None when there is not enough face data to judge.
    """

    stored = face_gallery.get(person_id, [])

    if len(face_samples) < FACE_REQUIRED_SAMPLES or not stored:
        return None

    current = np.mean(
        np.asarray(face_samples, dtype=np.float32),
        axis=0
    )

    norm = np.linalg.norm(current)

    if norm == 0:
        return None

    current = current / norm

    similarities = [
        cosine_similarity(current, stored_embedding)
        for stored_embedding in stored
    ]

    similarities = [
        value for value in similarities
        if value is not None
    ]

    return max(similarities) if similarities else None


# --------------------------------------------------
# SAVE VERIFIED TRACK'S FACE EMBEDDINGS
# --------------------------------------------------

def save_pending_face_embeddings(track_id, person_id):

    if track_id in face_saved_tracks:
        return

    embeddings = pending_face_embeddings.get(track_id, [])

    if len(embeddings) >= FACE_REQUIRED_SAMPLES:

        # If this Person ID already has face data, do not add a new
        # face template unless it is reasonably consistent with it.
        existing_faces = face_gallery.get(person_id, [])

        if existing_faces:

            current_embedding = np.mean(
                np.asarray(embeddings, dtype=np.float32),
                axis=0
            )

            norm = np.linalg.norm(current_embedding)

            if norm == 0:
                return

            current_embedding = current_embedding / norm

            similarities = [
                cosine_similarity(current_embedding, old_embedding)
                for old_embedding in existing_faces
            ]

            similarities = [
                value for value in similarities
                if value is not None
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

        saved = save_face_embeddings_to_database(
            person_id,
            embeddings
        )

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
        INSERT INTO Persons
        (Person_id, Reid_Embeddings, Face_Embeddings)
        VALUES (?, ?, ?)
        """,
        (person_id, "[]", "[]")
    )

    save_gallery_to_database(person_id)

    track_to_person[track_id] = person_id

    return person_id, status


def reid_run(person_crop, track_id):

    # ------------------------------------------
    # ALREADY IDENTIFIED TRACK
    # ------------------------------------------

    # Do not run the body embedding model repeatedly for the same
    # ByteTrack ID. Its identity has already been verified.
    if track_id in track_to_person:

        return track_to_person[track_id], "SAME PERSON"

    # ------------------------------------------
    # BODY EMBEDDING EXTRACTION
    # ------------------------------------------

    embedding = ReID_Model.embed(person_crop)[0].cpu().numpy()

    samples = pending_reid.setdefault(track_id, [])
    samples.append(embedding)

    # Keep the temporary list bounded.
    if len(samples) > FACE_MAX_BODY_WAIT_FRAMES:
        del samples[:-FACE_MAX_BODY_WAIT_FRAMES]

    if len(samples) < REID_CONFIRMATION_FRAMES:

        print(
            f"ReID Diagnostic: Track {track_id} "
            f"collecting {len(samples)}/{REID_CONFIRMATION_FRAMES} frames"
        )

        return None, f"VERIFYING {len(samples)}/{REID_CONFIRMATION_FRAMES}"

    # If one or two usable face samples have been collected, allow
    # a few more frames for a third sample before making a body-only
    # decision. If no face is visible, body Re-ID can proceed normally.
    face_samples = pending_face_embeddings.get(track_id, [])

    if (
        0 < len(face_samples) < FACE_REQUIRED_SAMPLES
        and len(samples) < FACE_MAX_BODY_WAIT_FRAMES
    ):

        return None, (
            f"WAITING FOR FACE "
            f"{len(face_samples)}/{FACE_REQUIRED_SAMPLES}"
        )

    body_samples = samples[-REID_CONFIRMATION_FRAMES:]
    pending_reid.pop(track_id, None)

    # ------------------------------------------
    # FIRST PERSON AFTER DATABASE RESET
    # ------------------------------------------

    if len(gallery) == 0:

        print("\n" + "=" * 55)
        print("NO STORED IDENTITIES FOUND")
        print("REGISTERING FIRST PERSON")
        print("=" * 55)

        result = create_new_person(
            body_samples,
            track_id,
            "NEW PERSON - VERIFIED"
        )

        print(f"Person ID {result[0]} CREATED SUCCESSFULLY")
        print("=" * 55 + "\n")

        return result

    # ------------------------------------------
    # BODY RE-ID MULTI-FRAME VOTING
    # ------------------------------------------

    active_person_ids = set(track_to_person.values())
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

            stored_scores = []

            for old_embedding in old_embeddings:

                similarity = cosine_similarity(
                    sample,
                    old_embedding
                )

                if similarity is not None:
                    stored_scores.append(similarity)

            person_similarity = max(
                stored_scores,
                default=-1.0
            )

            if person_similarity > best_similarity:

                second_best_similarity = best_similarity
                best_similarity = person_similarity
                best_person_id = old_person_id

            elif person_similarity > second_best_similarity:

                second_best_similarity = person_similarity

        if best_person_id is None:
            continue

        margin = (
            best_similarity - second_best_similarity
            if second_best_similarity >= 0
            else None
        )

        similarity_pass = (
            best_similarity >= REID_MIN_SIMILARITY
        )

        margin_pass = (
            margin is None or margin >= REID_MIN_MARGIN
        )

        print(
            f"Frame {frame_number}: Person={best_person_id}, "
            f"Similarity={best_similarity:.5f}, "
            f"Margin={margin if margin is not None else 'N/A'}"
        )

        if similarity_pass and margin_pass:
            frame_votes.append(best_person_id)

    vote_counts = {}

    for voted_person_id in frame_votes:

        vote_counts[voted_person_id] = (
            vote_counts.get(voted_person_id, 0) + 1
        )

    body_person_id = None
    body_votes = 0

    if vote_counts:

        body_person_id = max(
            vote_counts,
            key=vote_counts.get
        )

        body_votes = vote_counts[body_person_id]

        print(
            f"Body Re-ID candidate: Person {body_person_id}, "
            f"{body_votes}/{REID_CONFIRMATION_FRAMES} votes"
        )

        if body_votes < REID_REQUIRED_VOTES:
            body_person_id = None

    else:
        print("Body Re-ID: No reliable candidate.")

    # ------------------------------------------
    # FACE RECOGNITION
    # ------------------------------------------

    face_person_id, face_similarity, face_margin = match_face_identity(
        face_samples,
        active_person_ids
    )

    # ------------------------------------------
    # FACE VETO
    # ------------------------------------------

    # A clearly different face cancels a body-only match. Body embeddings
    # from a generic detector are weak, so the face has the final say.
    if body_person_id is not None and face_person_id is None:

        face_sim = face_similarity_to_person(
            face_samples,
            body_person_id
        )

        if face_sim is not None and face_sim < FACE_DIFFERENT_PERSON_MAX:

            print(
                f"Body matched Person {body_person_id} but face disagrees "
                f"({face_sim:.3f}). Body match rejected."
            )

            body_person_id = None

    # If face recognition confidently identifies a different person
    # from body Re-ID, reject the identity instead of assigning either.
    if (
        body_person_id is not None
        and face_person_id is not None
        and body_person_id != face_person_id
    ):

        print(
            "IDENTITY CONFLICT: Body Re-ID and Face Recognition "
            "identified different people. Assignment rejected."
        )
        return None, "IDENTITY CONFLICT - VERIFY AGAIN"

    # ------------------------------------------
    # FACE + BODY MATCH
    # ------------------------------------------

    if face_person_id is not None:

        person_id = face_person_id

        if body_person_id == person_id:

            # Only extend the body gallery when BOTH signals agree.
            gallery[person_id].extend(body_samples)
            save_gallery_to_database(person_id)

            track_to_person[track_id] = person_id

            print(
                f"Person {person_id} verified by BOTH face and body."
            )

            return person_id, "FACE + BODY VERIFIED"

        # A strong face match can identify a returning person even
        # when body Re-ID does not produce a reliable match.
        track_to_person[track_id] = person_id

        print(
            f"Person {person_id} verified by FACE recognition."
        )

        return person_id, "FACE VERIFIED"

    # ------------------------------------------
    # BODY-ONLY FALLBACK
    # ------------------------------------------

    if body_person_id is not None:

        person_id = body_person_id

        # CHANGED: no gallery.extend() here. A body-only match is weak,
        # so it must not add embeddings that could pollute this identity.
        track_to_person[track_id] = person_id

        print(
            f"Person {person_id} verified by BODY Re-ID. "
            "No contradicting face evidence was available."
        )

        return person_id, "BODY RE-ID VERIFIED"

    # ------------------------------------------
    # NO MATCH
    # ------------------------------------------

    print("\nFINAL RESULT: NO RELIABLE MATCH")

    if REID_DIAGNOSTIC_MODE:

        print("No new Person ID will be created in diagnostic mode.")
        print("=" * 55 + "\n")

        return None, "NO MATCH - DIAGNOSTIC"

    print("Creating a NEW Person ID.")
    print("=" * 55 + "\n")

    return create_new_person(
        body_samples,
        track_id,
        "NEW PERSON - VERIFIED"
    )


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

            INSIDE = max(0, IN_COUNT - OUT_COUNT)

            save_occupancy_history()

            save_enter_time(person_id)

            print("CONFIRMED PERSON ENTER")

            print(
                f"IN = {IN_COUNT} | OUT = {OUT_COUNT} | INSIDE = {INSIDE}"
            )

            if event_image is not None:

                current_time = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                image_path = os.path.join(
                    CAPTURED_IMAGES_DIR,
                    f"Person_{person_id}_ENTER_{current_time}.jpg"
                )

                cv2.imwrite(image_path, event_image)

        elif event_type == "EXIT":

            OUT_COUNT += 1

            INSIDE = max(0, IN_COUNT - OUT_COUNT)

            save_occupancy_history()

            save_exit_time(person_id)

            print("CONFIRMED PERSON EXIT")

            print(
                f"IN = {IN_COUNT} | OUT = {OUT_COUNT} | INSIDE = {INSIDE}"
            )


# --------------------------------------------------
# LOAD BODY AND FACE EMBEDDINGS FROM DATABASE
# --------------------------------------------------

def load_gallery_from_database():

    global next_person_id

    cursor.execute(
        """
        SELECT Person_id, Reid_Embeddings, Face_Embeddings
        FROM Persons
        """
    )

    data = cursor.fetchall()

    for Person_id, Embeddings, Face_Embeddings in data:

        # Load body embeddings
        try:
            Embeddings = json.loads(Embeddings)

        except (json.JSONDecodeError, TypeError):
            Embeddings = []

        gallery[Person_id] = []

        for Embedding in Embeddings:

            Embedding = np.array(Embedding)

            if Embedding.shape == (256,):
                gallery[Person_id].append(Embedding)

        # Load face embeddings
        try:
            Face_Embeddings = json.loads(Face_Embeddings)

        except (json.JSONDecodeError, TypeError):
            Face_Embeddings = []

        face_gallery[Person_id] = []

        for Face_Embedding in Face_Embeddings:

            Face_Embedding = np.array(
                Face_Embedding,
                dtype=np.float32
            )

            if Face_Embedding.shape == (512,):

                face_gallery[Person_id].append(
                    Face_Embedding
                )

    next_person_id = max(
        gallery.keys(),
        default=0
    ) + 1

    print("Body identity records loaded:", len(gallery))
    print("Face identity records loaded:", len(face_gallery))


load_gallery_from_database()


# --------------------------------------------------
# DISPLAY DATABASE INFORMATION
# --------------------------------------------------

print(f"DAY{day_number}_ENTRY : ")

cursor.execute(
    f"""
    SELECT Person_id, DAY{day_number}_Enter
    FROM Persons
    """
)

print(cursor.fetchall())


print(f"DAY{day_number}_EXIT : ")

cursor.execute(
    f"""
    SELECT Person_id, DAY{day_number}_Exit
    FROM Persons
    """
)

print(cursor.fetchall())


# --------------------------------------------------
# DASHBOARD COMMUNICATION TIMERS
# --------------------------------------------------

last_frame_sent = 0
last_stats_sent = 0
last_processing_time = 0


# --------------------------------------------------
# MAIN PROGRAM LOOP
# --------------------------------------------------

try:

    while True:

        reload_settings()

        ret, frame = cap.read()

        if ret is not True:

            print("Camera is not capturing")

            break

        clean_frame = frame.copy()

        # ------------------------------------------
        # KEYBOARD CONTROL
        # ------------------------------------------

        if msvcrt.kbhit():

            key = msvcrt.getch().lower()

            if key == b'q':

                print("PROGRAM STOPPED")

                break

            elif key == b'r':

                reset_database()

                print("DATABASE RESET")

        # ------------------------------------------
        # FRAME DIMENSIONS
        # ------------------------------------------

        height, width = frame.shape[:2]

        line_y = int(height * 0.55)

        # ------------------------------------------
        # PROCESSING FPS CONTROL
        # ------------------------------------------

        target_fps = float(settings["camera"]["fps"])

        processing_interval = 1.0 / max(target_fps, 1)

        current_time = time.time()

        if current_time - last_processing_time < processing_interval:
            continue

        last_processing_time = current_time

        # ------------------------------------------
        # YOLO TRACKING
        # ------------------------------------------

        yolo_start_time = time.time()

        Results = Model.track(
            source=frame,
            persist=True,
            tracker=RUNTIME_TRACKER_PATH,
            conf=confidence_threshold,
            device="intel:gpu",
            verbose=False
        )

        yolo_end_time = time.time()

        yolo_time = yolo_end_time - yolo_start_time

        print(f"YOLO Time: {yolo_time * 1000:.1f} ms")

        if "fps_start_time" not in globals():

            fps_start_time = time.time()
            processed_frames = 0

        processed_frames += 1

        if time.time() - fps_start_time >= 1:

            print("YOLO Processing FPS:", processed_frames)

            processed_frames = 0
            fps_start_time = time.time()

        # ------------------------------------------
        # VIRTUAL LINE
        # ------------------------------------------

        cv2.line(
            frame,
            (0, line_y),
            (width, line_y),
            (255, 0, 0),
            7
        )

        active_track_ids = set()

        # ------------------------------------------
        # PERSON DETECTION
        # ------------------------------------------

        for i in range(len(Results[0].boxes)):

            box = Results[0].boxes.xyxy[i]

            class_id = int(Results[0].boxes.cls[i])

            confidence = float(
                Results[0].boxes.conf[i]
            )

            if Results[0].boxes.id is None:
                continue

            track_id = int(
                Results[0].boxes.id[i]
            )

            active_track_ids.add(track_id)

            label = (
                f"PersonID = {track_id} | {confidence:.2f}"
            )

            if class_id == 0 and confidence >= confidence_threshold:

                x1, y1, x2, y2 = map(int, box)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 200),
                    7
                )

                center_x = (x1 + x2) // 2

                center_y = (y1 + y2) // 2

                crossed_enter = False

                crossed_exit = False

                # ----------------------------------
                # VIRTUAL LINE CROSSING
                # ----------------------------------

                if track_id not in track_side:

                    track_side[track_id] = center_y < line_y

                else:

                    previous_side = track_side[track_id]

                    current_side = center_y < line_y

                    crossed_enter = (
                        previous_side is False
                        and current_side is True
                    )

                    crossed_exit = (
                        previous_side is True
                        and current_side is False
                    )

                    if previous_side != current_side:

                        track_side[track_id] = current_side

                track_last_seen[track_id] = time.time()

                if crossed_enter:

                    event_image = clean_frame[y1:y2, x1:x2].copy()

                    pending_events.setdefault(track_id, []).append(
                        ("ENTER", event_image)
                    )

                elif crossed_exit:

                    pending_events.setdefault(track_id, []).append(
                        ("EXIT", None)
                    )

                # ----------------------------------
                # PERSON CENTER DOT
                # ----------------------------------

                cv2.circle(
                    frame,
                    (center_x, center_y),
                    7,
                    (0, 0, 255),
                    -1
                )

                # ----------------------------------
                # PERSON CROP
                # ----------------------------------

                person_crop = clean_frame[y1:y2, x1:x2]

                crop_height = y2 - y1

                crop_width = x2 - x1

                if (
                    crop_height >= 250
                    and crop_width >= 150
                    and person_crop.size > 0
                ):

                    # ----------------------------------
                    # BLUR CHECK
                    # ----------------------------------

                    gray_crop = cv2.cvtColor(
                        person_crop,
                        cv2.COLOR_BGR2GRAY
                    )

                    blur_score = cv2.Laplacian(
                        gray_crop,
                        cv2.CV_64F
                    ).var()

                    blur_threshold = max(
                        5,
                        (1.0 - detection_sensitivity) * 80
                    )

                    if blur_score >= blur_threshold:

                        # ----------------------------------
                        # FACE EMBEDDING EXTRACTION
                        # ----------------------------------

                        face_samples = pending_face_embeddings.get(
                            track_id,
                            []
                        )

                        if (
                            track_id not in face_saved_tracks
                            and len(face_samples) < FACE_REQUIRED_SAMPLES
                            and time.time() - face_last_check.get(track_id, 0)
                            >= FACE_CHECK_INTERVAL
                        ):

                            face_last_check[track_id] = time.time()

                            face_embedding = extract_face_embedding(
                                person_crop
                            )

                            if face_embedding is not None:

                                samples = pending_face_embeddings.setdefault(
                                    track_id,
                                    []
                                )

                                if len(samples) < FACE_REQUIRED_SAMPLES:
                                    samples.append(face_embedding)

                                    print(
                                        f"Face samples: Track {track_id} "
                                        f"{len(samples)}/{FACE_REQUIRED_SAMPLES}"
                                    )

                        # ----------------------------------
                        # BODY RE-ID INPUT
                        # ----------------------------------

                        person_crop = cv2.resize(
                            person_crop,
                            (150, 250)
                        )

                        reid_start_time = time.perf_counter()

                        person_id, status = reid_run(
                            person_crop,
                            track_id
                        )

                        reid_end_time = time.perf_counter()

                        reid_time = (
                            reid_end_time - reid_start_time
                        ) * 1000

                        print(f"ReID Time: {reid_time:.2f} ms")

                        if person_id is None:

                            display_text = (
                                f"VERIFYING IDENTITY - {status}"
                            )

                            cv2.putText(
                                frame,
                                display_text,
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 165, 255),
                                2
                            )

                        else:

                            # Save face embeddings only after identity
                            # has been verified.
                            save_pending_face_embeddings(
                                track_id,
                                person_id
                            )

                            process_pending_events(
                                track_id,
                                person_id
                            )

                            print(
                                f"Person: {person_id} - {status}"
                            )

                            cv2.putText(
                                frame,
                                f"Person: {person_id} - {status}",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 0, 0),
                                2
                            )

        # ------------------------------------------
        # REMOVE OLD TRACK IDS
        # ------------------------------------------

        current_time = time.time()

        for old_track_id in list(track_last_seen):

            if (
                old_track_id not in active_track_ids
                and current_time - track_last_seen[old_track_id] > 3
            ):

                track_last_seen.pop(old_track_id, None)

                track_to_person.pop(old_track_id, None)

                track_side.pop(old_track_id, None)

                pending_reid.pop(old_track_id, None)

                pending_face_embeddings.pop(old_track_id, None)

                face_saved_tracks.discard(old_track_id)
                face_last_check.pop(old_track_id, None)

                if old_track_id in pending_events:

                    print(
                        f"Track {old_track_id} disappeared with queued events; "
                        "events are being retained pending identity confirmation."
                    )

        # Clean old mappings
        for old_track_id in list(track_to_person):

            if (
                old_track_id not in active_track_ids
                and old_track_id not in track_last_seen
            ):

                track_to_person.pop(old_track_id, None)

        for old_track_id in list(track_side):

            if (
                old_track_id not in active_track_ids
                and old_track_id not in track_last_seen
            ):

                track_side.pop(old_track_id, None)

        # ------------------------------------------
        # SEND CAMERA FRAME TO DASHBOARD
        # ------------------------------------------

        if time.time() - last_frame_sent >= 0.1:

            success, buffer = cv2.imencode(
                ".jpg",
                frame
            )

            if success:

                try:

                    response = requests.post(
                        "http://127.0.0.1:5000/update_frame",
                        data=buffer.tobytes(),
                        headers={
                            "Content-Type": "image/jpeg"
                        },
                        timeout=0.5
                    )

                    if response.status_code != 200:

                        print(
                            "Frame sending failed:",
                            response.status_code
                        )

                except requests.exceptions.RequestException as error:

                    print(
                        "Dashboard connection error:",
                        error
                    )

            last_frame_sent = time.time()

        # ------------------------------------------
        # SEND STATISTICS TO DASHBOARD
        # ------------------------------------------

        if time.time() - last_stats_sent >= 1:

            try:

                response = requests.post(
                    "http://127.0.0.1:5000/update_stats",
                    json={
                        "occupancy": INSIDE,
                        "entries": IN_COUNT,
                        "exits": OUT_COUNT
                    },
                    timeout=0.5
                )

                if response.status_code != 200:

                    print(
                        "Stats sending failed:",
                        response.status_code
                    )

            except requests.exceptions.RequestException as error:

                print(
                    "Stats sending error:",
                    error
                )

            last_stats_sent = time.time()

        # ------------------------------------------
        # DISPLAY TRACKING WINDOW
        # ------------------------------------------

        cv2.imshow(
            "Person Tracking",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):

            print("PROGRAM STOPPED")

            break


finally:

    cap.release()

    cv2.destroyAllWindows()

    conn.close()

    if os.path.exists(RUNTIME_TRACKER_PATH):

        os.remove(RUNTIME_TRACKER_PATH)

    print(f"INSIDE = {INSIDE}")
