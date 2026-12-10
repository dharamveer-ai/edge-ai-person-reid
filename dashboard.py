
from flask import Flask, render_template, Response, request, jsonify, send_from_directory
import cv2
import numpy as np
import threading
import time
import sqlite3
import os
import math
import copy
from datetime import datetime, date, timedelta
from settings_manager import load_settings, save_settings

# Raspberry Pi hardware monitoring.
# On Windows, system_health.py may not be present. Keep the dashboard usable
# without Raspberry Pi-specific monitoring, while using the real module
# automatically whenever it is available (for example, on the Raspberry Pi).
try:
    from system_health import (
        get_system_health,
        start_health_logger,
        get_temperature_history,
        get_daywise_temperature_history
    )
    SYSTEM_HEALTH_AVAILABLE = True

except ModuleNotFoundError as error:
    if error.name != "system_health":
        raise

    SYSTEM_HEALTH_AVAILABLE = False
    print(
        "WARNING: system_health.py was not found. "
        "System health monitoring will be unavailable on this computer."
    )

    def get_system_health():
        return {
            "temperature_c": None,
            "cpu_percent": None,
            "memory_percent": None,
            "memory_used_mb": None,
            "memory_total_mb": None,
            "status": "Unavailable"
        }

    def start_health_logger(database_path, interval_seconds=60):
        # No Raspberry Pi hardware-health logger is available on this computer.
        return None

    def get_temperature_history(database_path):
        return []

    def get_daywise_temperature_history(database_path, start_date):
        return []


# --------------------------------------------------
# FLASK APPLICATION
# --------------------------------------------------

app = Flask(__name__, template_folder="Python_Project/templates")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_PATH = os.path.join(BASE_DIR, "person_database.db")
CAPTURED_IMAGES_DIR = os.path.join(BASE_DIR, "captured_images")

print("DASHBOARD DATABASE PATH:", os.path.abspath(DATABASE_PATH))


# --------------------------------------------------
# DEFAULT SETTINGS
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
        "tracking_buffer": 90,
        "face_similarity": 0.45,
        "face_different_person_max": 0.45,
        "body_similarity": 0.985,
        "reid_similarity": 0.8,
        "pose_similarity": 0.98
    },
    "alerts": {
        "near_capacity_percent": 80,
        "over_capacity_percent": 100,
        "pi_temperature_c": 75,
        "camera_disconnected": True
    },
    "project": {
        "start_date": "2026-11-07"
    },
    "appearance": {
        "theme": "dark",
        "refresh_interval": 1000
    }
}


# --------------------------------------------------
# GLOBAL VARIABLES
# --------------------------------------------------

latest_frame = None
last_frame_received = 0

frame_lock = threading.Lock()
stats_lock = threading.Lock()
settings_lock = threading.Lock()

dashboard_stats = {
    "occupancy": 0,
    "entries": 0,
    "exits": 0
}

settings = {}


# --------------------------------------------------
# SETTINGS HELPER FUNCTIONS
# --------------------------------------------------

def merge_settings(saved_settings):

    merged = copy.deepcopy(DEFAULT_SETTINGS)

    if not isinstance(saved_settings, dict):
        return merged

    for section, values in saved_settings.items():

        if section in merged and isinstance(values, dict):
            merged[section].update(values)

    return merged


def get_current_settings():

    global settings

    with settings_lock:

        try:
            saved_settings = load_settings()
            settings = merge_settings(saved_settings)

        except Exception as error:
            print("Settings loading error:", error)
            settings = merge_settings(settings)

        return copy.deepcopy(settings)


settings = get_current_settings()


def get_project_start_date_value():

    current_settings = get_current_settings()

    try:
        return date.fromisoformat(
            current_settings["project"]["start_date"]
        )

    except (ValueError, TypeError, KeyError):
        return date(2026, 11, 7)


# --------------------------------------------------
# VALIDATION HELPER FUNCTIONS
# --------------------------------------------------

def is_number(value):

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_integer(value, name, minimum=1, maximum=None):

    if not is_number(value) or int(value) != value:
        raise ValueError(f"{name} must be a whole number.")

    value = int(value)

    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")

    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must not exceed {maximum}.")

    return value


def validate_similarity(value, name):

    if not is_number(value):
        raise ValueError(f"{name} must be a number.")

    value = float(value)

    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1.")

    return value


# --------------------------------------------------
# SETTINGS VALIDATION
# --------------------------------------------------

def validate_settings_data(data):

    if not isinstance(data, dict):
        raise ValueError("Invalid settings data.")

    sections = [
        "room", "camera", "ai",
        "alerts", "project", "appearance"
    ]

    for section in sections:

        if section in data and not isinstance(data[section], dict):
            raise ValueError(f"Invalid {section} settings.")

    updated = get_current_settings()

    # ROOM SETTINGS

    room = data.get("room", {})

    if "name" in room:

        if not isinstance(room["name"], str) or not room["name"].strip():
            raise ValueError("Room name cannot be empty.")

        updated["room"]["name"] = room["name"].strip()

    for key in [
        "capacity",
        "max_occupancy",
        "evacuation_rate_per_minute"
    ]:

        if key in room:
            updated["room"][key] = validate_integer(room[key], key)

    if updated["room"]["max_occupancy"] < updated["room"]["capacity"]:
        raise ValueError(
            "Maximum occupancy cannot be less than room capacity."
        )

    # CAMERA SETTINGS

    camera = data.get("camera", {})

    if "source" in camera:

        source = camera["source"]

        if not isinstance(source, (str, int)):
            raise ValueError("Camera source must be a string or number.")

        updated["camera"]["source"] = str(source)

    for key in ["width", "height", "fps"]:

        if key in camera:
            updated["camera"][key] = validate_integer(
                camera[key], f"Camera {key}"
            )

    # AI AND TRACKING SETTINGS

    ai = data.get("ai", {})

    similarity_keys = [
        "confidence",
        "detection_sensitivity",
        "face_similarity",
        "face_different_person_max",
        "body_similarity",
        "reid_similarity",
        "pose_similarity"
    ]

    for key in similarity_keys:

        if key in ai:
            updated["ai"][key] = validate_similarity(ai[key], key)

    if "tracking_buffer" in ai:
        updated["ai"]["tracking_buffer"] = validate_integer(
            ai["tracking_buffer"], "Tracking buffer"
        )

    # ALERT SETTINGS

    alerts = data.get("alerts", {})

    for key in ["near_capacity_percent", "over_capacity_percent"]:

        if key in alerts:
            updated["alerts"][key] = validate_integer(
                alerts[key], key, minimum=1, maximum=200
            )

    if (
        updated["alerts"]["near_capacity_percent"]
        > updated["alerts"]["over_capacity_percent"]
    ):
        raise ValueError(
            "Near-capacity percentage cannot exceed over-capacity percentage."
        )

    if "camera_disconnected" in alerts:

        if not isinstance(alerts["camera_disconnected"], bool):
            raise ValueError(
                "Camera disconnected alert must be true or false."
            )

        updated["alerts"]["camera_disconnected"] = alerts["camera_disconnected"]

    if "pi_temperature_c" in alerts:

        value = alerts["pi_temperature_c"]

        if not is_number(value) or not 1 <= value <= 150:
            raise ValueError(
                "Temperature limit must be between 1 and 150."
            )

        updated["alerts"]["pi_temperature_c"] = float(value)

    # PROJECT SETTINGS

    project = data.get("project", {})

    if "start_date" in project:

        value = project["start_date"]

        if not isinstance(value, str):
            raise ValueError("Project starting date must be a date.")

        try:
            date.fromisoformat(value)

        except ValueError:
            raise ValueError(
                "Invalid project starting date. Use YYYY-MM-DD."
            )

        updated["project"]["start_date"] = value

    # APPEARANCE SETTINGS

    appearance = data.get("appearance", {})

    if "theme" in appearance:

        if appearance["theme"] not in ["dark", "light"]:
            raise ValueError("Theme must be dark or light.")

        updated["appearance"]["theme"] = appearance["theme"]

    if "refresh_interval" in appearance:

        updated["appearance"]["refresh_interval"] = validate_integer(
            appearance["refresh_interval"],
            "Refresh interval",
            minimum=250,
            maximum=60000
        )

    return updated


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_db_connection():

    conn = sqlite3.connect(DATABASE_PATH, timeout=10)
    conn.row_factory = sqlite3.Row

    return conn


# --------------------------------------------------
# CREATE OCCUPANCY HISTORY TABLE
# --------------------------------------------------

def create_occupancy_table():

    conn = get_db_connection()

    try:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS OccupancyHistory (
                ID INTEGER PRIMARY KEY AUTOINCREMENT,
                Occupancy INTEGER,
                Recorded_At TEXT
            )
        """)

        conn.commit()

    finally:
        conn.close()


# --------------------------------------------------
# DATE AND TIME HELPERS
# --------------------------------------------------

def validate_date(selected_date):

    try:
        datetime.strptime(selected_date, "%Y-%m-%d")
        return True

    except (ValueError, TypeError):
        return False


def parse_event_time(event_time):

    try:

        parsed_time = datetime.fromisoformat(event_time)

        if parsed_time.tzinfo is not None:
            parsed_time = parsed_time.astimezone().replace(tzinfo=None)

        return parsed_time

    except (ValueError, TypeError):
        return None


# --------------------------------------------------
# DWELL TIME CALCULATION
# --------------------------------------------------

def calculate_average_dwell_time():

    conn = get_db_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT Person_id, Event_type, Event_time
            FROM Events
            ORDER BY Event_id ASC
        """)

        rows = cursor.fetchall()

    except sqlite3.Error as error:

        print("Dwell time database error:", error)
        return "Data unavailable"

    finally:
        conn.close()

    pending_entries = {}
    completed_durations = []

    for row in rows:

        person_id = row["Person_id"]
        event_type = row["Event_type"]

        event_time = parse_event_time(row["Event_time"])

        if event_time is None:
            continue

        if event_type == "ENTER":

            if person_id not in pending_entries:
                pending_entries[person_id] = event_time

        elif event_type == "EXIT":

            if person_id in pending_entries:

                entry_time = pending_entries.pop(person_id)

                duration = (event_time - entry_time).total_seconds()

                if duration >= 0:
                    completed_durations.append(duration)

    if not completed_durations:
        return "No completed visits"

    average_seconds = sum(completed_durations) / len(completed_durations)
    average_minutes = average_seconds / 60

    if average_minutes < 1:
        return "Less than 1 min"

    return f"{average_minutes:.1f} min"


# --------------------------------------------------
# EVACUATION TIME CALCULATION
# --------------------------------------------------

def calculate_evacuation_time(occupancy, evacuation_rate):

    if occupancy <= 0:
        return "0 min"

    if evacuation_rate <= 0:
        return "Rate not configured"

    evacuation_seconds = (occupancy / evacuation_rate) * 60

    if evacuation_seconds < 60:
        return f"{math.ceil(evacuation_seconds)} sec"

    evacuation_minutes = math.ceil(evacuation_seconds / 60)

    return f"~ {evacuation_minutes} min (estimated)"


# --------------------------------------------------
# PROJECT STARTING DATE API
# --------------------------------------------------

@app.route("/get_project_start_date")
def get_project_start_date():

    project_start_date = get_project_start_date_value()

    return jsonify({
        "start_date": project_start_date.strftime("%Y-%m-%d")
    })


# --------------------------------------------------
# DASHBOARD HOME PAGE
# --------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# --------------------------------------------------
# FULL GALLERY PAGE
# --------------------------------------------------

@app.route("/gallery")
def gallery():
    return render_template("gallery.html")


# --------------------------------------------------
# RECEIVE CAMERA FRAMES FROM PRACTICE2.PY
# --------------------------------------------------

@app.route("/update_frame", methods=["POST"])
def update_frame():

    global latest_frame
    global last_frame_received

    frame_data = request.get_data()

    if not frame_data:
        return "Empty frame received", 400

    frame = cv2.imdecode(
        np.frombuffer(frame_data, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if frame is None:
        return "Invalid camera frame", 400

    with frame_lock:

        latest_frame = frame_data
        last_frame_received = time.time()

    return "Frame received", 200


# --------------------------------------------------
# RECEIVE STATISTICS FROM PRACTICE2.PY
# --------------------------------------------------

@app.route("/update_stats", methods=["POST"])
def update_stats():

    global dashboard_stats

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({
            "status": "error",
            "message": "Invalid data"
        }), 400

    try:

        new_stats = {}

        for key in ["occupancy", "entries", "exits"]:

            value = data.get(key, 0)

            if isinstance(value, bool):
                raise ValueError

            value = int(value)

            if value < 0:
                raise ValueError

            new_stats[key] = value

    except (ValueError, TypeError, OverflowError):

        return jsonify({
            "status": "error",
            "message": "Invalid statistics"
        }), 400

    with stats_lock:
        dashboard_stats = new_stats

    return jsonify({
        "status": "success"
    })


# --------------------------------------------------
# SEND STATISTICS TO DASHBOARD
# --------------------------------------------------

@app.route("/get_stats")
def get_stats():

    with stats_lock:
        current_stats = dashboard_stats.copy()

    # Calculate today's unique persons.
    # A Person_id is counted only if it has at least
    # one confirmed ENTER event today.
    # Multiple ENTER events by the same person count once.

    today = date.today().strftime("%Y-%m-%d")

    conn = get_db_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT COUNT(DISTINCT Person_id) AS unique_persons
            FROM Events
            WHERE Event_type = 'ENTER'
            AND DATE(Event_time) = ?
            AND Person_id IS NOT NULL
        """, (today,))

        result = cursor.fetchone()

        unique_persons = result["unique_persons"] or 0

    except sqlite3.Error as error:

        print("Unique persons database error:", error)
        unique_persons = 0

    finally:
        conn.close()

    current_stats["unique_persons"] = unique_persons

    return jsonify(current_stats)


# --------------------------------------------------
# CAMERA CONNECTION STATUS
# --------------------------------------------------

def is_camera_connected():

    with frame_lock:
        received_time = last_frame_received

    if received_time == 0:
        return False, received_time

    return time.time() - received_time <= 5, received_time


@app.route("/get_camera_status")
def get_camera_status():

    current_settings = get_current_settings()

    connected, received_time = is_camera_connected()

    alert_enabled = current_settings["alerts"].get(
        "camera_disconnected", True
    )

    return jsonify({
        "connected": connected,
        "disconnected_alert": alert_enabled and not connected,
        "last_frame_received": received_time
    })


# --------------------------------------------------
# NEW: RASPBERRY PI SYSTEM HEALTH
# --------------------------------------------------

@app.route("/get_system_health")
def get_system_health_route():

    health = get_system_health()

    connected, received_time = is_camera_connected()

    health["camera"] = {
        "connected": connected,
        "last_frame_received": received_time
    }

    temperature_limit = get_current_settings()["alerts"]["pi_temperature_c"]
    temperature = health["temperature_c"]

    health["temperature_limit_c"] = temperature_limit
    health["temperature_alert"] = (
        temperature is not None and temperature >= temperature_limit
    )

    return jsonify(health)


# --------------------------------------------------
# NEW: TEMPERATURE HISTORY (24 HOUR OR DAYWISE)
# --------------------------------------------------

@app.route("/get_temperature_history")
def get_temperature_history_route():

    mode = request.args.get("mode", "24h")

    if mode == "daywise":

        return jsonify(
            get_daywise_temperature_history(
                DATABASE_PATH,
                get_project_start_date_value()
            )
        )

    return jsonify(get_temperature_history(DATABASE_PATH))


# --------------------------------------------------
# DYNAMIC ROOM INFORMATION
# --------------------------------------------------

@app.route("/get_room_info")
def get_room_info():

    current_settings = get_current_settings()

    room_settings = current_settings["room"]
    alert_settings = current_settings["alerts"]
    appearance_settings = current_settings["appearance"]

    room_capacity = room_settings["capacity"]
    max_occupancy = room_settings["max_occupancy"]

    evacuation_rate = room_settings["evacuation_rate_per_minute"]

    with stats_lock:

        occupancy = max(
            0,
            int(dashboard_stats.get("occupancy", 0))
        )

    average_dwell_time = calculate_average_dwell_time()

    evacuation_time = calculate_evacuation_time(
        occupancy,
        evacuation_rate
    )

    near_limit = (
        room_capacity * alert_settings["near_capacity_percent"] / 100
    )

    over_limit = (
        max_occupancy * alert_settings["over_capacity_percent"] / 100
    )

    if occupancy >= over_limit:
        occupancy_status = "Over Capacity"

    elif occupancy >= near_limit:
        occupancy_status = "Near Capacity"

    else:
        occupancy_status = "Normal"

    return jsonify({
        "room_name": room_settings["name"],
        "capacity": room_capacity,
        "max_occupancy": max_occupancy,
        "occupancy": occupancy,
        "occupancy_status": occupancy_status,
        "average_dwell_time": average_dwell_time,
        "evacuation_time": evacuation_time,
        "evacuation_rate_per_minute": evacuation_rate,
        "refresh_interval": appearance_settings["refresh_interval"]
    })


# --------------------------------------------------
# TODAY'S HOURLY AVERAGE AND PEAK OCCUPANCY
# --------------------------------------------------

@app.route("/get_occupancy_history")
def get_occupancy_history():

    current_time = datetime.now()

    today_start = datetime.combine(
        date.today(),
        datetime.min.time()
    )

    conn = get_db_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT Occupancy, Recorded_At
            FROM OccupancyHistory
            WHERE datetime(Recorded_At) <= datetime(?)
            ORDER BY datetime(Recorded_At) DESC, ID DESC
            LIMIT 1
        """, (
            today_start.strftime("%Y-%m-%d %H:%M:%S"),
        ))

        previous_record = cursor.fetchone()

        occupancy = (
            previous_record["Occupancy"]
            if previous_record is not None
            else 0
        )

        cursor.execute("""
            SELECT Occupancy, Recorded_At
            FROM OccupancyHistory
            WHERE datetime(Recorded_At) > datetime(?)
            AND datetime(Recorded_At) <= datetime(?)
            ORDER BY datetime(Recorded_At) ASC, ID ASC
        """, (
            today_start.strftime("%Y-%m-%d %H:%M:%S"),
            current_time.strftime("%Y-%m-%d %H:%M:%S")
        ))

        records = cursor.fetchall()

    finally:
        conn.close()

    history = []

    for row in records:

        event_time = parse_event_time(row["Recorded_At"])

        if event_time is not None:
            history.append((event_time, row["Occupancy"]))

    labels = []
    average_values = []
    peak_values = []

    record_index = 0

    for hour in range(24):

        hour_start = today_start + timedelta(hours=hour)
        hour_end = hour_start + timedelta(hours=1)

        labels.append(
            hour_start.strftime("%I %p").lstrip("0")
        )

        if hour_start >= current_time:

            average_values.append(0)
            peak_values.append(0)

            continue

        calculation_end = min(hour_end, current_time)

        total_person_seconds = 0
        total_seconds = 0

        peak_occupancy = occupancy
        interval_start = hour_start

        while record_index < len(history):

            event_time, new_occupancy = history[record_index]

            if event_time >= calculation_end:
                break

            if event_time < interval_start:

                occupancy = new_occupancy

                peak_occupancy = max(
                    peak_occupancy,
                    occupancy
                )

                record_index += 1
                continue

            duration = (
                event_time - interval_start
            ).total_seconds()

            total_person_seconds += occupancy * duration
            total_seconds += duration

            occupancy = new_occupancy

            peak_occupancy = max(
                peak_occupancy,
                occupancy
            )

            interval_start = event_time
            record_index += 1

        duration = (
            calculation_end - interval_start
        ).total_seconds()

        total_person_seconds += occupancy * duration
        total_seconds += duration

        peak_occupancy = max(
            peak_occupancy,
            occupancy
        )

        if total_seconds > 0:
            average_occupancy = total_person_seconds / total_seconds
        else:
            average_occupancy = 0

        average_values.append(round(average_occupancy, 2))
        peak_values.append(peak_occupancy)

    return jsonify({
        "labels": labels,
        "average": average_values,
        "peak": peak_values,
        "average_occupancy": average_values,
        "peak_occupancy": peak_values
    })


# --------------------------------------------------
# TODAY'S RECENT EVENTS
# --------------------------------------------------

@app.route("/get_events")
@app.route("/get_recent_events")
def get_events():

    today = date.today().strftime("%Y-%m-%d")

    conn = get_db_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT Person_id, Event_type, Event_time
            FROM Events
            WHERE DATE(Event_time) = ?
            ORDER BY Event_id DESC
        """, (today,))

        events = [dict(row) for row in cursor.fetchall()]

    finally:
        conn.close()

    return jsonify(events)


# --------------------------------------------------
# TODAY'S UNIQUE PERSONS
# --------------------------------------------------

@app.route("/get_today_persons")
def get_today_persons():

    today = date.today().strftime("%Y-%m-%d")

    conn = get_db_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT Person_id, Event_type, Event_time
            FROM Events
            WHERE DATE(Event_time) = ?
            ORDER BY Event_id ASC
        """, (today,))

        rows = cursor.fetchall()

    finally:
        conn.close()

    persons = {}

    for row in rows:

        person_id = row["Person_id"]

        if person_id not in persons:

            persons[person_id] = {
                "Person_id": person_id,
                "events": []
            }

        persons[person_id]["events"].append({
            "Event_type": row["Event_type"],
            "Event_time": row["Event_time"]
        })

    return jsonify(list(persons.values()))


# --------------------------------------------------
# PERSON HISTORY API
# --------------------------------------------------

@app.route("/person_history/<int:person_id>")
def person_history(person_id):

    selected_date = request.args.get(
        "date",
        date.today().strftime("%Y-%m-%d")
    )

    if not validate_date(selected_date):
        return jsonify({"error": "Invalid date"}), 400

    conn = get_db_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT Person_id, Event_type, Event_time
            FROM Events
            WHERE Person_id = ?
            AND DATE(Event_time) = ?
            ORDER BY Event_id ASC
        """, (
            person_id,
            selected_date
        ))

        events = [dict(row) for row in cursor.fetchall()]

    finally:
        conn.close()

    return jsonify({
        "Person_id": person_id,
        "date": selected_date,
        "events": events
    })


# --------------------------------------------------
# PERSON HISTORY WEBPAGE
# --------------------------------------------------

@app.route("/person/<int:person_id>")
def person_history_page(person_id):

    selected_date = request.args.get(
        "date",
        date.today().strftime("%Y-%m-%d")
    )

    if not validate_date(selected_date):
        return "Invalid date", 400

    return render_template(
        "person_history.html",
        person_id=person_id,
        selected_date=selected_date
    )


# --------------------------------------------------
# ALL DATES CONTAINING EVENTS
# --------------------------------------------------

@app.route("/get_event_dates")
def get_event_dates():

    conn = get_db_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT DISTINCT DATE(Event_time) AS event_date
            FROM Events
            ORDER BY event_date DESC
        """)

        dates = [
            row["event_date"]
            for row in cursor.fetchall()
        ]

    finally:
        conn.close()

    return jsonify(dates)


# --------------------------------------------------
# DATE-WISE PERSON GALLERY
# --------------------------------------------------

@app.route("/get_gallery")
def get_gallery():

    conn = get_db_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT Person_id, Event_type, Event_time
            FROM Events
            ORDER BY Event_time ASC
        """)

        rows = cursor.fetchall()

    finally:
        conn.close()

    gallery = {}

    project_start_date = get_project_start_date_value()
    today = date.today()

    current_date = project_start_date

    while current_date <= today:

        event_date = current_date.strftime("%Y-%m-%d")

        gallery[event_date] = {
            "date": event_date,
            "persons": {}
        }

        current_date += timedelta(days=1)

    for row in rows:

        person_id = row["Person_id"]
        event_type = row["Event_type"]
        event_time = row["Event_time"]

        if not isinstance(event_time, str) or len(event_time) < 10:
            continue

        event_date = event_time[:10]

        if event_date not in gallery:
            continue

        if person_id not in gallery[event_date]["persons"]:

            gallery[event_date]["persons"][person_id] = {
                "Person_id": person_id,
                "entries": 0,
                "exits": 0,
                "events": [],
                "photo_url": None
            }

        person = gallery[event_date]["persons"][person_id]

        if event_type == "ENTER":
            person["entries"] += 1

        elif event_type == "EXIT":
            person["exits"] += 1

        person["events"].append({
            "Event_type": event_type,
            "Event_time": event_time
        })

    if os.path.isdir(CAPTURED_IMAGES_DIR):

        try:
            image_files = os.listdir(CAPTURED_IMAGES_DIR)

        except OSError:
            image_files = []

        for event_date, day_data in gallery.items():

            date_code = event_date.replace("-", "")

            for person_id, person in day_data["persons"].items():

                image_prefix = (
                    f"Person_{person_id}_ENTER_{date_code}_"
                )

                matching_images = [
                    filename
                    for filename in image_files
                    if (
                        filename.startswith(image_prefix)
                        and filename.lower().endswith(".jpg")
                    )
                ]

                if matching_images:

                    matching_images.sort()

                    person["photo_url"] = (
                        "/gallery_image/" + matching_images[-1]
                    )

    result = []

    for event_date in sorted(gallery.keys(), reverse=True):

        day_data = gallery[event_date]

        day_data["persons"] = sorted(
            day_data["persons"].values(),
            key=lambda person: person["Person_id"]
        )

        result.append(day_data)

    return jsonify(result)


# --------------------------------------------------
# SERVE CAPTURED PERSON PHOTOGRAPHS
# --------------------------------------------------

@app.route("/gallery_image/<path:filename>")
def gallery_image(filename):

    return send_from_directory(
        CAPTURED_IMAGES_DIR,
        filename
    )


# --------------------------------------------------
# LIVE CAMERA FRAME GENERATOR
# --------------------------------------------------

def generate_frames():

    global latest_frame

    while True:

        with frame_lock:
            frame_data = latest_frame

        if frame_data is None:

            frame = np.zeros(
                (360, 640, 3),
                dtype=np.uint8
            )

            cv2.putText(
                frame,
                "Waiting for camera...",
                (145, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (180, 180, 180),
                2,
                cv2.LINE_AA
            )

        else:

            frame = cv2.imdecode(
                np.frombuffer(frame_data, dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

            if frame is None:
                time.sleep(0.03)
                continue

        current_settings = get_current_settings()

        room_name = current_settings.get(
            "room", {}
        ).get(
            "name", "Room 1"
        )

        cv2.rectangle(
            frame,
            (10, 10),
            (300, 55),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            room_name,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        success, buffer = cv2.imencode(".jpg", frame)

        if not success:
            time.sleep(0.03)
            continue

        output_frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + output_frame
            + b'\r\n'
        )

        time.sleep(0.03)


# --------------------------------------------------
# LIVE VIDEO STREAMING
# --------------------------------------------------

@app.route("/video")
def video():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# --------------------------------------------------
# GET ALL DASHBOARD SETTINGS
# --------------------------------------------------

@app.route("/get_settings", methods=["GET"])
def get_settings_route():

    current_settings = get_current_settings()

    return jsonify(current_settings)


# --------------------------------------------------
# SAVE DASHBOARD SETTINGS
# --------------------------------------------------

@app.route("/save_settings", methods=["POST"])
def save_settings_route():

    global settings

    data = request.get_json(silent=True)

    try:

        updated_settings = validate_settings_data(data)

        with settings_lock:

            save_settings(updated_settings)

            settings = copy.deepcopy(updated_settings)

        return jsonify({
            "success": True,
            "message": "Settings saved successfully.",
            "settings": settings
        })

    except (ValueError, TypeError, KeyError) as error:

        return jsonify({
            "success": False,
            "message": str(error)
        }), 400

    except OSError as error:

        return jsonify({
            "success": False,
            "message": "Could not save settings: " + str(error)
        }), 500


# --------------------------------------------------
# START FLASK SERVER
# --------------------------------------------------

if __name__ == "__main__":

    create_occupancy_table()

    # NEW: log Raspberry Pi temperature, CPU and RAM every 60 seconds
    start_health_logger(DATABASE_PATH, interval_seconds=60)

    print("--------------------------------------")
    print("ROOM OCCUPANCY DASHBOARD STARTING")
    print("--------------------------------------")
    print("Database:", DATABASE_PATH)
    print("Camera stream: http://localhost:5000/video")
    print("Dashboard: http://localhost:5000")
    print("System health: http://localhost:5000/get_system_health")
    print("--------------------------------------")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True,
        use_reloader=False
    )
