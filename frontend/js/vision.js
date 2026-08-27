// The web replacement for OpenCV's VideoCapture + imshow loop.
//
// Camera I/O is getUserMedia -> <video> -> <canvas>, and MediaPipe runs as WASM
// right here in the browser, so no video ever leaves the machine. The same
// gesture_recognizer.task the desktop app used is served from our own origin;
// its result carries both the canned gesture categories (page 1) and the 21 hand
// landmarks (pages 2 and 3), so one model covers everything.

import {
  FilesetResolver,
  GestureRecognizer,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";

const WASM_ROOT =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const MODEL_URL = "/models/gesture_recognizer.task";

let recognizerPromise = null;

export function loadRecognizer() {
  if (!recognizerPromise) {
    recognizerPromise = (async () => {
      const fileset = await FilesetResolver.forVisionTasks(WASM_ROOT);

      return GestureRecognizer.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
        runningMode: "VIDEO",
        numHands: 1,
      });
    })();
  }

  return recognizerPromise;
}

/** Flatten a MediaPipe landmark list into the [[x, y, z], ...] rows we store. */
export function toRows(landmarks) {
  return landmarks.map((point) => [point.x, point.y, point.z]);
}

export class GestureCamera {
  /**
   * @param {HTMLVideoElement} video
   * @param {HTMLCanvasElement} canvas
   * @param {(result: object, timestampMs: number) => void} onResult
   */
  constructor(video, canvas, onResult) {
    this.video = video;
    this.canvas = canvas;
    this.onResult = onResult;
    this.context = canvas.getContext("2d");
    this.drawer = new DrawingUtils(this.context);
    this.running = false;
    this.stream = null;
    this.lastTimestamp = -1;
    this.drawLandmarks = true;
  }

  get isRunning() {
    return this.running;
  }

  async start() {
    if (this.running) return;

    const recognizer = await loadRecognizer();

    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });

    this.video.srcObject = this.stream;
    await this.video.play();

    this.canvas.width = this.video.videoWidth || 960;
    this.canvas.height = this.video.videoHeight || 720;

    this.running = true;
    this.recognizer = recognizer;

    this.#loop();
  }

  stop() {
    this.running = false;

    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }

    this.video.srcObject = null;
    this.context.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  #loop = () => {
    if (!this.running) return;

    if (this.video.readyState >= 2) {
      // VIDEO mode needs strictly increasing timestamps, same rule as the
      // frame_number * 33 counter in recognize.py.
      let timestamp = Math.round(performance.now());

      if (timestamp <= this.lastTimestamp) {
        timestamp = this.lastTimestamp + 1;
      }

      this.lastTimestamp = timestamp;

      let result = null;

      try {
        result = this.recognizer.recognizeForVideo(this.video, timestamp);
      } catch (error) {
        console.error("recognizeForVideo failed", error);
      }

      this.#render(result);

      if (result) {
        this.onResult(result, timestamp);
      }
    }

    requestAnimationFrame(this.#loop);
  };

  #render(result) {
    const { context, canvas } = this;

    context.save();
    // Mirror the preview so it behaves like a mirror for the user. The landmarks
    // we send to the server stay unmirrored, and both training and recognition
    // use those raw values, so the two always agree.
    context.translate(canvas.width, 0);
    context.scale(-1, 1);
    context.drawImage(this.video, 0, 0, canvas.width, canvas.height);

    if (this.drawLandmarks && result && result.landmarks) {
      for (const landmarks of result.landmarks) {
        this.drawer.drawConnectors(landmarks, GestureRecognizer.HAND_CONNECTIONS, {
          color: "#8ab4ff",
          lineWidth: 3,
        });
        this.drawer.drawLandmarks(landmarks, { color: "#ffffff", radius: 3 });
      }
    }

    context.restore();
  }
}

/**
 * Requires a verdict to hold for a few frames in a row before it counts.
 * Single-frame hits flicker badly and produce false positives.
 */
export class Stabilizer {
  constructor(framesToConfirm = 3) {
    this.framesToConfirm = framesToConfirm;
    this.streak = 0;
    this.active = false;
  }

  /** @returns {"enter"|"leave"|null} the transition this frame caused, if any. */
  push(hit) {
    if (hit) {
      this.streak += 1;

      if (!this.active && this.streak >= this.framesToConfirm) {
        this.active = true;
        return "enter";
      }
    } else {
      this.streak = 0;

      if (this.active) {
        this.active = false;
        return "leave";
      }
    }

    return null;
  }

  reset() {
    this.streak = 0;
    this.active = false;
  }
}

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

/** Draw a stored [[x, y, z], ...] pose into a small preview canvas. */
export function drawPose(canvas, rows, options = {}) {
  const context = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const padding = options.padding ?? 8;

  context.clearRect(0, 0, width, height);
  context.fillStyle = options.background ?? "#0f1524";
  context.fillRect(0, 0, width, height);

  if (!rows || rows.length === 0) return;

  const xs = rows.map((point) => point[0]);
  const ys = rows.map((point) => point[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);

  // Fit the pose into the box while keeping its aspect ratio.
  const scale = Math.min(
    (width - 2 * padding) / Math.max(maxX - minX, 1e-6),
    (height - 2 * padding) / Math.max(maxY - minY, 1e-6)
  );

  const offsetX = (width - (maxX - minX) * scale) / 2;
  const offsetY = (height - (maxY - minY) * scale) / 2;

  // Mirrored horizontally to match the mirrored live preview.
  const project = (point) => [
    width - (offsetX + (point[0] - minX) * scale),
    offsetY + (point[1] - minY) * scale,
  ];

  context.strokeStyle = options.color ?? "#8ab4ff";
  context.lineWidth = 2;

  for (const [from, to] of HAND_CONNECTIONS) {
    const [x1, y1] = project(rows[from]);
    const [x2, y2] = project(rows[to]);

    context.beginPath();
    context.moveTo(x1, y1);
    context.lineTo(x2, y2);
    context.stroke();
  }

  context.fillStyle = "#ffffff";

  for (const point of rows) {
    const [x, y] = project(point);

    context.beginPath();
    context.arc(x, y, 2.5, 0, Math.PI * 2);
    context.fill();
  }
}
