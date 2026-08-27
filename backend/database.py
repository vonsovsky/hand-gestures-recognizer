"""SQLite storage for predefined and custom gestures."""

import json
import os
import sqlite3
from typing import Iterator

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# In a container the working directory is wiped on every deploy, so the database
# has to sit on a mounted volume instead. GESTURES_DB points there in production
# (see fly.toml); locally it defaults to the project directory.
DB_PATH = os.environ.get("GESTURES_DB") or os.path.join(BASE_DIR, "gestures.db")

# Canned gestures shipped inside gesture_recognizer.task. The "label" column has
# to match the model's category_name exactly, the "name" is what the UI shows.
PREDEFINED_GESTURES = [
    ("Victory", "Victory", "Index and middle finger up, forming a V."),
    ("Closed Fist", "Closed_Fist", "All fingers curled into a fist."),
    ("Open Palm", "Open_Palm", "All fingers extended, palm facing the camera."),
    ("Thumbs Up", "Thumb_Up", "Fist with the thumb pointing up."),
    ("Thumbs Down", "Thumb_Down", "Fist with the thumb pointing down."),
    ("Pointing Up", "Pointing_Up", "Index finger extended upwards."),
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS predefined_gestures (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    label       TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    sort_order  INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS custom_gestures (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- One row per captured hand position. "landmarks" is a JSON array of 21 [x, y, z]
-- triplets, exactly as they came out of MediaPipe (same values train.py wrote to
-- gestures.csv). Normalisation happens at comparison time, not at storage time.
CREATE TABLE IF NOT EXISTS gesture_samples (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    gesture_id INTEGER NOT NULL REFERENCES custom_gestures(id) ON DELETE CASCADE,
    landmarks  TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_samples_gesture ON gesture_samples(gesture_id);
"""


def connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def get_db() -> Iterator[sqlite3.Connection]:
    """FastAPI dependency: one connection per request, committed on success."""
    connection = connect()

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db() -> None:
    # On Fly the volume is mounted at /data before we start, but running the
    # image without a volume would leave the directory missing entirely.
    parent = os.path.dirname(DB_PATH)

    if parent:
        os.makedirs(parent, exist_ok=True)

    connection = connect()

    try:
        connection.executescript(SCHEMA)

        for sort_order, (name, label, description) in enumerate(PREDEFINED_GESTURES):
            connection.execute(
                """
                INSERT INTO predefined_gestures (name, label, description, sort_order)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(label) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    sort_order = excluded.sort_order
                """,
                (name, label, description, sort_order),
            )

        connection.commit()
    finally:
        connection.close()


def import_gestures_csv(csv_path: str) -> int:
    """Migrate the desktop app's gestures.csv into the custom gesture tables.

    Returns the number of samples imported. A gesture that already has samples is
    skipped entirely, so the import is safe to re-run and never duplicates rows.
    """
    import csv

    if not os.path.exists(csv_path):
        return 0

    connection = connect()
    imported = 0

    try:
        # Decided once, up front: whether a gesture had samples *before* this
        # import started. Re-checking per row would see the rows we just inserted
        # and abandon the import after the first one.
        already_trained = {
            row["name"]
            for row in connection.execute(
                """
                SELECT g.name FROM custom_gestures g
                WHERE EXISTS (SELECT 1 FROM gesture_samples s WHERE s.gesture_id = g.id)
                """
            )
        }

        gesture_ids = {
            row["name"]: row["id"]
            for row in connection.execute("SELECT id, name FROM custom_gestures")
        }

        with open(csv_path, newline="") as file:
            for row in csv.DictReader(file):
                gesture_name = row["gesture"]

                if gesture_name in already_trained:
                    continue

                gesture_id = gesture_ids.get(gesture_name)

                if gesture_id is None:
                    cursor = connection.execute(
                        "INSERT INTO custom_gestures (name, description) VALUES (?, ?)",
                        (gesture_name, "Imported from gestures.csv"),
                    )
                    gesture_id = cursor.lastrowid
                    gesture_ids[gesture_name] = gesture_id

                landmarks = [
                    [float(row["x%d" % i]), float(row["y%d" % i]), float(row["z%d" % i])]
                    for i in range(21)
                ]

                connection.execute(
                    "INSERT INTO gesture_samples (gesture_id, landmarks) VALUES (?, ?)",
                    (gesture_id, json.dumps(landmarks)),
                )
                imported += 1

        connection.commit()
    finally:
        connection.close()

    return imported
