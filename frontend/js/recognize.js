// Page 3: live kNN recognition of the custom gestures.
//
// Landmarks go to the backend over a WebSocket (63 floats per frame, ~15 fps),
// the kNN vote happens in Python against the SQLite samples, and the verdict
// comes straight back.

import { api, toast } from "./api.js";
import { GestureCamera, Stabilizer, toRows } from "./vision.js";

const SEND_INTERVAL_MS = 66; // ~15 requests per second is plenty for a hand.

const frame = document.getElementById("camera-frame");
const badge = document.getElementById("badge");
const placeholder = document.getElementById("placeholder");
const logElement = document.getElementById("log");
const startButton = document.getElementById("start");
const stopButton = document.getElementById("stop");

const out = {
  name: document.getElementById("out-name"),
  best: document.getElementById("out-best"),
  distance: document.getElementById("out-distance"),
  confidence: document.getElementById("out-confidence"),
  votes: document.getElementById("out-votes"),
};

const settings = { threshold: 1.2, k: 5, frames: 4 };

let socket = null;
let lastSent = 0;
let frameCounter = 0;
let pending = false;

let stabilizer = new Stabilizer(settings.frames);

const camera = new GestureCamera(
  document.getElementById("video"),
  document.getElementById("canvas"),
  handleFrame
);

function log(message, isHit = false) {
  const line = document.createElement("div");

  line.className = isHit ? "hit" : "";
  line.textContent = `${new Date().toLocaleTimeString()}  ${message}`;

  logElement.prepend(line);

  while (logElement.childElementCount > 200) {
    logElement.lastElementChild.remove();
  }
}

function connect() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";

  socket = new WebSocket(`${protocol}://${location.host}/ws/recognize`);

  socket.addEventListener("message", (event) => {
    pending = false;
    handleVerdict(JSON.parse(event.data));
  });

  socket.addEventListener("close", () => {
    pending = false;

    if (camera.isRunning) {
      log("Connection lost, reconnecting…");
      setTimeout(connect, 1000);
    }
  });

  socket.addEventListener("error", () => log("WebSocket error"));
}

function handleFrame(result) {
  const hand = result.landmarks?.[0];

  if (!hand) {
    handleVerdict({ recognized: false, reason: "no_hand" });
    return;
  }

  const now = performance.now();

  // Throttle, and never queue up a backlog of frames behind a slow reply.
  if (pending || now - lastSent < SEND_INTERVAL_MS) return;
  if (!socket || socket.readyState !== WebSocket.OPEN) return;

  lastSent = now;
  pending = true;
  frameCounter += 1;

  socket.send(
    JSON.stringify({
      landmarks: toRows(hand),
      k: settings.k,
      threshold: settings.threshold,
      frame: frameCounter,
    })
  );
}

function handleVerdict(result) {
  out.name.textContent = result.gesture_name ?? "—";
  out.best.textContent = result.best_gesture_name ?? "—";
  out.distance.textContent = result.distance != null ? result.distance.toFixed(3) : "—";
  out.confidence.textContent =
    result.confidence != null ? `${Math.round(result.confidence * 100)}%` : "—";
  out.votes.textContent = result.k ? `${result.votes} / ${result.k}` : "—";

  if (result.reason === "no_training_data") {
    badge.textContent = "No trained gestures yet";
    return;
  }

  const transition = stabilizer.push(Boolean(result.recognized));

  if (transition === "enter") {
    console.log(
      `Recognized custom gesture: ${result.gesture_name} ` +
        `(distance ${result.distance}, confidence ${result.confidence}, ` +
        `votes ${result.votes}/${result.k})`
    );
    log(`✓ ${result.gesture_name}  d=${result.distance}  votes=${result.votes}/${result.k}`, true);
  }

  frame.classList.toggle("hit", stabilizer.active);
  badge.classList.toggle("hit", stabilizer.active);
  badge.textContent = stabilizer.active
    ? `✓ ${result.gesture_name}`
    : result.reason === "no_hand"
      ? "No hand in view"
      : "Watching…";
}

async function start() {
  startButton.disabled = true;
  placeholder.textContent = "Starting camera…";

  try {
    await camera.start();

    connect();

    placeholder.classList.add("hidden");
    stopButton.disabled = false;
    badge.textContent = "Watching…";
    log("Camera started");
  } catch (error) {
    startButton.disabled = false;
    placeholder.classList.remove("hidden");
    placeholder.textContent = `Camera unavailable: ${error.message}`;
    toast("Could not start the camera", true);
  }
}

function stop() {
  camera.stop();
  stabilizer.reset();

  if (socket) {
    socket.close();
    socket = null;
  }

  startButton.disabled = false;
  stopButton.disabled = true;

  frame.classList.remove("hit");
  badge.classList.remove("hit");
  badge.textContent = "Idle";

  placeholder.textContent = "Press “Start camera” to begin recognizing.";
  placeholder.classList.remove("hidden");

  log("Camera stopped");
}

startButton.addEventListener("click", start);
stopButton.addEventListener("click", stop);

function bindSlider(id, key, format) {
  const input = document.getElementById(id);
  const label = document.getElementById(`${id}-value`);

  input.addEventListener("input", () => {
    settings[key] = Number(input.value);
    label.textContent = format(settings[key]);

    if (key === "frames") {
      stabilizer = new Stabilizer(settings.frames);
    }
  });
}

bindSlider("threshold", "threshold", (value) => value.toFixed(2));
bindSlider("k", "k", (value) => String(value));
bindSlider("frames", "frames", (value) => String(value));

window.addEventListener("pagehide", stop);

api
  .listCustom()
  .then((gestures) => {
    const trained = gestures.filter((gesture) => gesture.sample_count > 0);
    const list = document.getElementById("trained");

    if (trained.length === 0) {
      list.innerHTML =
        '<li class="empty-state">Nothing trained yet — add samples on page 2.</li>';
      return;
    }

    list.innerHTML = trained
      .map(
        (gesture) => `
          <li class="gesture-item" style="cursor:default">
            <div class="name">${gesture.name}</div>
            <div class="meta">${gesture.sample_count} samples</div>
          </li>`
      )
      .join("");
  })
  .catch((error) => toast(`Could not load gestures: ${error.message}`, true));
