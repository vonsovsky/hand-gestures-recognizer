FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so code edits do not invalidate the wheel layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# gesture_recognizer.task (8 MB) is served to the browser from /models, and
# gestures.csv seeds the database on first boot against an empty volume.
COPY gesture_recognizer.task gestures.csv ./
COPY backend/ ./backend/
COPY frontend/ ./frontend/

# The volume is mounted here; see fly.toml.
ENV GESTURES_DB=/data/gestures.db

EXPOSE 8080

# One worker on purpose: SQLite and the in-process kNN cache both assume a single
# writer. Concurrency comes from async I/O, which is plenty when a recognition
# takes well under a millisecond.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
