// Page 1: recognize one of the gestures baked into gesture_recognizer.task.
// This is recognize.py, but the camera loop lives in the browser.

import { api, toast } from "./api.js";
import { GestureCamera, Stabilizer } from "./vision.js";

const listElement = document.getElementById("gesture-list");
const frame = document.getElementById("camera-frame");
const badge = document.getElementById("badge");
const placeholder = document.getElementById("placeholder");
const stopButton = document.getElementById("stop");
const minScoreInput = document.getElementById("min-score");
const minScoreValue = document.getElementById("min-score-value");

const out = {
  target: document.getElementById("out-target"),
  detected: document.getElementById("out-detected"),
  score: document.getElementById("out-score"),
  hits: document.getElementById("out-hits"),
};

let target = null;
let hits = 0;
let minScore = Number(minScoreInput.value);

const stabilizer = new Stabilizer(3);

const camera = new GestureCamera(
  document.getElementById("video"),
  document.getElementById("canvas"),
  handleResult
);

function handleResult(result) {
  const top = result.gestures?.[0]?.[0] ?? null;
  const name = top && top.categoryName !== "None" ? top.categoryName : null;

  out.detected.textContent = name ?? "—";
  out.score.textContent = name ? top.score.toFixed(2) : "—";

  const isMatch = Boolean(target) && name === target.label && top.score >= minScore;
  const transition = stabilizer.push(isMatch);

  if (transition === "enter") {
    hits += 1;
    out.hits.textContent = String(hits);
    console.log(`Recognized: ${target.label} (${top.score.toFixed(2)})`);
  }

  frame.classList.toggle("hit", stabilizer.active);
  badge.classList.toggle("hit", stabilizer.active);
  badge.textContent = stabilizer.active
    ? `✓ ${target.name}`
    : target
      ? `Show: ${target.name}`
      : "Idle";
}

async function selectGesture(gesture, element) {
  target = gesture;
  hits = 0;
  stabilizer.reset();

  document
    .querySelectorAll(".gesture-item")
    .forEach((item) => item.classList.toggle("selected", item === element));

  out.target.textContent = `${gesture.name} (${gesture.label})`;
  out.hits.textContent = "0";
  badge.textContent = `Show: ${gesture.name}`;

  if (camera.isRunning) return;

  placeholder.textContent = "Starting camera…";

  try {
    await camera.start();

    placeholder.classList.add("hidden");
    stopButton.disabled = false;
  } catch (error) {
    placeholder.classList.remove("hidden");
    placeholder.textContent = `Camera unavailable: ${error.message}`;
    toast("Could not start the camera", true);
  }
}

function renderList(gestures) {
  listElement.innerHTML = "";

  for (const gesture of gestures) {
    const item = document.createElement("li");

    item.className = "gesture-item";
    item.innerHTML = `
      <div class="name">${gesture.name}</div>
      <div class="meta">${gesture.description}</div>
      <div class="meta" style="margin-top:6px"><span class="tag">${gesture.label}</span></div>
    `;

    item.addEventListener("click", () => selectGesture(gesture, item));
    listElement.appendChild(item);
  }
}

stopButton.addEventListener("click", () => {
  camera.stop();
  stabilizer.reset();

  target = null;
  stopButton.disabled = true;

  frame.classList.remove("hit");
  badge.classList.remove("hit");
  badge.textContent = "Idle";

  placeholder.textContent = "Select a gesture on the left to turn on the camera.";
  placeholder.classList.remove("hidden");

  document
    .querySelectorAll(".gesture-item")
    .forEach((item) => item.classList.remove("selected"));

  out.target.textContent = "—";
  out.detected.textContent = "—";
  out.score.textContent = "—";
});

minScoreInput.addEventListener("input", () => {
  minScore = Number(minScoreInput.value);
  minScoreValue.textContent = minScore.toFixed(2);
});

window.addEventListener("pagehide", () => camera.stop());

api
  .listPredefined()
  .then(renderList)
  .catch((error) => toast(`Could not load gestures: ${error.message}`, true));
