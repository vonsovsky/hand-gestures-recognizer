"""FastAPI entry point: JSON API, the MediaPipe model file and the three pages."""

import os

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .database import BASE_DIR, import_gestures_csv, init_db
from .routers import custom, predefined, recognize

FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
MODEL_PATH = os.path.join(BASE_DIR, "gesture_recognizer.task")

app = FastAPI(title="Gesture Recognition", version="1.0.0")

app.include_router(predefined.router)
app.include_router(custom.router)
app.include_router(recognize.router)


@app.on_event("startup")
def startup() -> None:
    init_db()

    # First run only: carry the desktop app's training data over.
    imported = import_gestures_csv(os.path.join(BASE_DIR, "gestures.csv"))

    if imported:
        print("Imported %d samples from gestures.csv" % imported)


@app.get("/models/gesture_recognizer.task")
def gesture_model():
    """Served from our own origin so the WASM runtime can fetch it without CORS."""
    return FileResponse(
        MODEL_PATH,
        media_type="application/octet-stream",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_available": os.path.exists(MODEL_PATH)}


# Must be mounted last so it does not shadow the API routes above.
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
