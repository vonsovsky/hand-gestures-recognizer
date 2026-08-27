"""Page 2: CRUD for custom gestures plus the training samples behind them."""

import json
import sqlite3
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Response

from ..database import get_db
from ..schemas import (
    CustomGesture,
    CustomGestureCreate,
    CustomGestureUpdate,
    SamplesPayload,
)

router = APIRouter(prefix="/api/custom-gestures", tags=["custom"])

SELECT_GESTURE = """
SELECT g.id,
       g.name,
       g.description,
       g.created_at,
       g.updated_at,
       (SELECT COUNT(*) FROM gesture_samples s WHERE s.gesture_id = g.id) AS sample_count
FROM custom_gestures g
"""


def _fetch(db: sqlite3.Connection, gesture_id: int) -> CustomGesture:
    row = db.execute(SELECT_GESTURE + " WHERE g.id = ?", (gesture_id,)).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="Custom gesture not found")

    return CustomGesture(**dict(row))


@router.get("", response_model=List[CustomGesture])
def list_custom(db: sqlite3.Connection = Depends(get_db)):
    rows = db.execute(SELECT_GESTURE + " ORDER BY g.name COLLATE NOCASE").fetchall()

    return [CustomGesture(**dict(row)) for row in rows]


@router.post("", response_model=CustomGesture, status_code=201)
def create_custom(payload: CustomGestureCreate, db: sqlite3.Connection = Depends(get_db)):
    try:
        cursor = db.execute(
            "INSERT INTO custom_gestures (name, description) VALUES (?, ?)",
            (payload.name, payload.description),
        )
    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=409, detail="A gesture with this name already exists"
        )

    return _fetch(db, cursor.lastrowid)


@router.patch("/{gesture_id}", response_model=CustomGesture)
def update_custom(
    gesture_id: int,
    payload: CustomGestureUpdate,
    db: sqlite3.Connection = Depends(get_db),
):
    _fetch(db, gesture_id)

    updates = payload.model_dump(exclude_none=True)

    if not updates:
        raise HTTPException(status_code=400, detail="Nothing to update")

    assignments = ", ".join("%s = ?" % column for column in updates)
    values = list(updates.values()) + [gesture_id]

    try:
        db.execute(
            "UPDATE custom_gestures SET %s, updated_at = datetime('now') WHERE id = ?"
            % assignments,
            values,
        )
    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=409, detail="A gesture with this name already exists"
        )

    return _fetch(db, gesture_id)


@router.delete("/{gesture_id}", status_code=204)
def delete_custom(gesture_id: int, db: sqlite3.Connection = Depends(get_db)):
    _fetch(db, gesture_id)

    db.execute("DELETE FROM custom_gestures WHERE id = ?", (gesture_id,))

    return Response(status_code=204)


@router.get("/{gesture_id}/samples")
def list_samples(gesture_id: int, db: sqlite3.Connection = Depends(get_db)):
    _fetch(db, gesture_id)

    rows = db.execute(
        "SELECT id, landmarks, created_at FROM gesture_samples WHERE gesture_id = ? ORDER BY id",
        (gesture_id,),
    ).fetchall()

    return [
        {
            "id": row["id"],
            "created_at": row["created_at"],
            "landmarks": json.loads(row["landmarks"]),
        }
        for row in rows
    ]


@router.put("/{gesture_id}/samples", response_model=CustomGesture)
def replace_samples(
    gesture_id: int, payload: SamplesPayload, db: sqlite3.Connection = Depends(get_db)
):
    """Store a freshly recorded training run, discarding any previous one."""
    _fetch(db, gesture_id)

    db.execute("DELETE FROM gesture_samples WHERE gesture_id = ?", (gesture_id,))

    db.executemany(
        "INSERT INTO gesture_samples (gesture_id, landmarks) VALUES (?, ?)",
        [(gesture_id, json.dumps(sample)) for sample in payload.samples],
    )

    db.execute(
        "UPDATE custom_gestures SET updated_at = datetime('now') WHERE id = ?",
        (gesture_id,),
    )

    return _fetch(db, gesture_id)


@router.post("/{gesture_id}/samples", response_model=CustomGesture, status_code=201)
def append_samples(
    gesture_id: int, payload: SamplesPayload, db: sqlite3.Connection = Depends(get_db)
):
    """Add another training run on top of the existing samples."""
    _fetch(db, gesture_id)

    db.executemany(
        "INSERT INTO gesture_samples (gesture_id, landmarks) VALUES (?, ?)",
        [(gesture_id, json.dumps(sample)) for sample in payload.samples],
    )

    db.execute(
        "UPDATE custom_gestures SET updated_at = datetime('now') WHERE id = ?",
        (gesture_id,),
    )

    return _fetch(db, gesture_id)


@router.delete("/{gesture_id}/samples", response_model=CustomGesture)
def clear_samples(gesture_id: int, db: sqlite3.Connection = Depends(get_db)):
    _fetch(db, gesture_id)

    db.execute("DELETE FROM gesture_samples WHERE gesture_id = ?", (gesture_id,))
    db.execute(
        "UPDATE custom_gestures SET updated_at = datetime('now') WHERE id = ?",
        (gesture_id,),
    )

    return _fetch(db, gesture_id)
