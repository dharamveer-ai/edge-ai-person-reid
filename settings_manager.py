import json
import os
import tempfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Shared data folder. Default: same folder as this file.
# In Docker, DATA_DIR=/data so the dashboard and main.py share one settings.json.
DATA_DIR = os.environ.get("DATA_DIR", BASE_DIR)
os.makedirs(DATA_DIR, exist_ok=True)

SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")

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
        "reid_similarity": 0.85,
        "pose_similarity": 0.98,
        "tracking_buffer": 90
    },
    "alerts": {
        "near_capacity_percent": 80,
        "over_capacity_percent": 100,
        "camera_disconnected": True,
        "pi_temperature_c": 75
    },
    "project": {
        "start_date": "2026-11-07"
    },
    "appearance": {
        "theme": "dark",
        "refresh_interval": 1000
    }
}


def load_settings():
    if not os.path.exists(SETTINGS_FILE):
        save_settings(DEFAULT_SETTINGS)
        return json.loads(json.dumps(DEFAULT_SETTINGS))

    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as file:
            saved = json.load(file)

        # Missing settings ko default values se fill karo.
        settings = json.loads(json.dumps(DEFAULT_SETTINGS))

        for section, values in saved.items():
            if section in settings and isinstance(values, dict):
                settings[section].update(values)

        return settings

    except (json.JSONDecodeError, OSError):
        return json.loads(json.dumps(DEFAULT_SETTINGS))


def save_settings(settings):
    directory = os.path.dirname(SETTINGS_FILE)

    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=directory,
        delete=False
    ) as file:
        json.dump(settings, file, indent=4)
        temp_file = file.name

    os.replace(temp_file, SETTINGS_FILE)
