"""Page 1: the fixed list of gestures that gesture_recognizer.task knows."""

import sqlite3
from typing import List

from fastapi import APIRouter, Depends, HTTPException

from ..database import get_db
from ..schemas import PredefinedGesture

router = APIRouter(prefix="/api/predefined-gestures", tags=["predefined"])


@router.get("", response_model=List[PredefinedGesture])
def list_predefined(db: sqlite3.Connection = Depends(get_db)):
    rows = db.execute(
        "SELECT id, name, label, description FROM predefined_gestures ORDER BY sort_order, id"
    ).fetchall()

    return [PredefinedGesture(**dict(row)) for row in rows]


@router.get("/{gesture_id}", response_model=PredefinedGesture)
def get_predefined(gesture_id: int, db: sqlite3.Connection = Depends(get_db)):
    row = db.execute(
        "SELECT id, name, label, description FROM predefined_gestures WHERE id = ?",
        (gesture_id,),
    ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail="Predefined gesture not found")

    return PredefinedGesture(**dict(row))
