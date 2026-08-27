# Hand Gestures Recognizer

Recognizes hand gestures from a webcam in the browser: the six gestures built
into MediaPipe's `gesture_recognizer.task`, plus any custom gestures you train
yourself.

A rewrite of two desktop scripts (`recognize.py`, `train.py`) as a FastAPI +
SQLite web app with three pages.

## Installation

Requires **Python 3.9 or newer** (the container image uses 3.12) and a webcam.
Nothing else — the vision work happens in your browser, so the server needs
neither OpenCV nor MediaPipe.

```bash
git clone https://github.com/vonsovsky/hand-gestures-recognizer.git
cd hand-gestures-recognizer

python3 -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Running

```bash
uvicorn backend.main:app --reload
```

Open <http://127.0.0.1:8000> and allow camera access when prompted.

Use `127.0.0.1` rather than your LAN IP: browsers only expose the camera on a
secure origin, meaning `localhost` or HTTPS. Deployed on Fly you get HTTPS
automatically, so this only bites locally.

On first start the app creates `gestures.db`, seeds the six predefined gestures
and imports any existing `gestures.csv` as a custom gesture, so training data
from the desktop scripts is not lost. Re-running the import is a no-op.

### Tests

```bash
pip install -r requirements-dev.txt
python test_api.py
```

45 assertions covering the API, the kNN behaviour and the WebSocket. Exits
non-zero on failure, which is what gates the deploy in CI.

### The original desktop scripts

`recognize.py` and `train.py` still work unchanged. They need dependencies the
web app does not:

```bash
pip install -r requirements-desktop.txt
```

## Replacing OpenCV

The desktop app used `cv2.VideoCapture` to pull frames and MediaPipe in Python.
Neither exists in a browser, so:

| desktop | web |
| --- | --- |
| `cv2.VideoCapture(0)` | `navigator.mediaDevices.getUserMedia()` |
| `cv2.imshow` | `<canvas>` the video is drawn onto |
| `cv2.waitKey` loop | `requestAnimationFrame` loop |
| MediaPipe Python | `@mediapipe/tasks-vision` WASM, in the browser |

MediaPipe runs client-side, so **no video ever leaves the machine** — only 21
landmarks (63 floats) per frame go to the server. That also keeps latency low; a
recognition round-trip measures about 0.3 ms locally.

`gesture_recognizer.task` is served by FastAPI from `/models/...` and is used for
both jobs: its result carries the canned gesture categories *and* the hand
landmarks, so no second model is needed.

## The three pages

**Page 1 — `/index.html`, predefined gestures.** Lists the six gestures from
SQLite, whose `label` column matches the model's category names exactly. Clicking
one starts the camera and watches for it; a match draws a green border. Note the
model's real labels are `Thumb_Up` / `Thumb_Down`, not `Thumbs_Up`.

**Page 2 — `/custom.html`, custom gestures.** Full add / rename / delete, plus
training: the camera opens and you capture 10 positions, either one at a time
(button or SPACE, as in `train.py`) or with a 3-2-1 auto-capture. Every captured
pose is drawn as a skeleton thumbnail so you can see what was stored, and saving
writes the batch to SQLite. Deleting a gesture cascades to its samples.

**Page 3 — `/recognize.html`, custom recognition.** Streams landmarks over a
WebSocket; kNN runs in Python against the stored samples. Hits are written to
`console.log()` and turn the border green. Threshold, `k` and the stability
window are adjustable live, with a distance readout to tune against.

## How recognition works

Raw landmark coordinates depend on where your hand is, how far away it is and how
it is tilted, so comparing them directly mostly measures position rather than
shape. `backend/landmarks.py` therefore moves the wrist to the origin, divides by
the hand's own size, and rotates the wrist-to-knuckle bone upright. The z axis is
weighted 0.5 because MediaPipe's depth is inferred and noticeably noisier than
x and y.

`backend/knn.py` takes the `k` nearest stored samples, votes on the label, and
accepts the winner only if it has a majority **and** its closest sample is within
`threshold`. The threshold looks at the closest sample rather than the average of
the k winners, because a gesture recorded from several angles is legitimately
spread out and averaging in the far-side poses would reject good matches.

Threshold measured by leave-one-out over the bundled `gestures.csv`, which was
captured loosely and is a pessimistic case:

| threshold | recall | false accepts |
| --- | --- | --- |
| 0.8 | 71% | 0.0% |
| **1.2** | **86%** | **0.0%** |
| 1.6 | 95% | 0.0% |
| 2.0 | 100% | 1.5% |

The nearest false accept sits at 1.70, so the default of 1.2 keeps a wide margin.
On top of that the UI requires a verdict to hold for 4 consecutive frames before
it counts, which removes the flicker that single-frame matching produces.

For best results train each gesture with slight variations in angle and distance
rather than 10 near-identical frames.

## Deploying to Fly.io

### First deploy (once, from your machine)

```bash
curl -L https://fly.io/install.sh | sh
fly auth login

fly apps create hand-gestures-recognizer
fly volumes create gesture_data --region fra --size 1 --yes

fly deploy --ha=false
fly open
```

`fly launch` is deliberately not used: it regenerates `fly.toml` and would
discard the volume and concurrency settings.

### Continuous deployment

`.github/workflows/deploy.yml` runs the test suite on every push and pull request
to `main`, and deploys to Fly only when the tests pass on `main`. Pull requests
are tested but never deployed.

**One GitHub secret is required.** Create it under
*Settings → Secrets and variables → Actions → New repository secret*:

| Secret | Value |
| --- | --- |
| `FLY_API_TOKEN` | output of `fly tokens create deploy -x 8760h` |

```bash
fly tokens create deploy -x 8760h
```

Use `fly tokens create deploy`, not `fly auth token`. The former is scoped to
deploying this one app and expires (here after a year); the latter is a
full-access credential for your entire Fly account.

No Fly credentials are stored in this repository. `fly.toml` holds only
non-sensitive configuration, and the workflow reads the token from the GitHub
secret at run time.

### Notes on the Fly setup

**Camera access needs HTTPS**, which Fly terminates for you, so the deployed app
works where a plain `http://` host would not.

**The app must run on exactly one machine.** A Fly volume attaches to a single
machine and SQLite has a single writer, so a second instance would either fail to
boot or silently diverge. `fly.toml` pins `max_machines_running = 1` and both the
manual and CI deploys pass `--ha=false`. Verify with `fly status`; if a second
machine appears, remove it with `fly machine destroy <id>`.

The database sits on the volume at `/data/gestures.db` via `GESTURES_DB`. Keep it
that way — a database inside the container image is erased by every deploy.

The machine stops when idle (`auto_stop_machines`) and cold-starts on the next
request, taking a few seconds. Set `min_machines_running = 1` to keep it warm.

```bash
fly logs
fly status
fly ssh console -C "ls -la /data"    # confirm the database is on the volume
```

### Before you expose it

There is **no authentication**. Anyone who finds the URL can create, retrain and
delete gestures, and the training data is shared by every visitor. Fine for a
demo; put an auth layer in front of the `/api/custom-gestures` routes before
treating it as anything more.

## Layout

```
backend/
  main.py         FastAPI app, serves the API, the model and the pages
  database.py     schema, seeding, gestures.csv import
  landmarks.py    normalisation (position / scale / rotation invariance)
  knn.py          classifier + cached training set
  schemas.py      request and response models
  routers/        predefined.py, custom.py, recognize.py
frontend/
  index.html custom.html recognize.html
  js/vision.js    camera + MediaPipe (the OpenCV replacement)
  js/api.js       API client
  js/predefined.js js/custom.js js/recognize.js
test_api.py       end-to-end checks
Dockerfile        container image for Fly
fly.toml          Fly config: volume, HTTPS, single machine
.github/workflows/deploy.yml   test on push, deploy on green main
```
