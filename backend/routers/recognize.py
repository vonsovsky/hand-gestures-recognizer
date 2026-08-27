"""Page 3: kNN recognition, over HTTP for one-offs and WebSocket for live video."""

import sqlite3

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from .. import knn
from ..database import connect, get_db
from ..landmarks import InvalidLandmarks
from ..schemas import RecognizeRequest

router = APIRouter(tags=["recognize"])


@router.post("/api/recognize")
def recognize(payload: RecognizeRequest, db: sqlite3.Connection = Depends(get_db)):
    try:
        return knn.classify(db, payload.landmarks, k=payload.k, threshold=payload.threshold)
    except InvalidLandmarks as error:
        return {"recognized": False, "reason": "invalid_landmarks", "error": str(error)}


@router.websocket("/ws/recognize")
async def recognize_stream(websocket: WebSocket):
    """One frame in, one verdict out.

    The browser does the vision work and only sends 21 landmarks per frame, so
    this stays cheap enough to run at video rate.
    """
    await websocket.accept()

    connection = connect()

    try:
        while True:
            message = await websocket.receive_json()

            landmarks = message.get("landmarks")

            if not landmarks:
                await websocket.send_json({"recognized": False, "reason": "no_hand"})
                continue

            try:
                result = knn.classify(
                    connection,
                    landmarks,
                    k=int(message.get("k", knn.DEFAULT_K)),
                    threshold=float(message.get("threshold", knn.DEFAULT_THRESHOLD)),
                )
            except (InvalidLandmarks, TypeError, ValueError) as error:
                result = {
                    "recognized": False,
                    "reason": "invalid_landmarks",
                    "error": str(error),
                }

            # Echoed back so the client can drop verdicts for stale frames.
            result["frame"] = message.get("frame")

            await websocket.send_json(result)
    except WebSocketDisconnect:
        pass
    finally:
        connection.close()
