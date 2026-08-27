// Page 2: manage custom gestures and record their training samples.
// The desktop equivalent is train.py, where SPACE appended a landmark row to
// gestures.csv. Here we collect exactly 10 positions, show each one, and store
// the batch in SQLite.

import { api, toast } from "./api.js";
import { GestureCamera, drawPose, toRows } from "./vision.js";

const REQUIRED_SAMPLES = 10;

const listElement = document.getElementById("gesture-list");
const emptyElement = document.getElementById("empty");

let gestures = [];

// --- list ------------------------------------------------------------------

function render() {
  listElement.innerHTML = "";
  emptyElement.classList.toggle("hidden", gestures.length > 0);

  for (const gesture of gestures) {
    const trained = gesture.sample_count > 0;

    const item = document.createElement("li");

    item.className = "gesture-item";
    item.style.cursor = "default";
    item.innerHTML = `
      <div class="name">${gesture.name}</div>
      <div class="meta">${gesture.description || "No description"}</div>
      <div class="meta" style="margin-top:6px">
        <span class="tag ${trained ? "" : "warn"}">
          ${trained ? `${gesture.sample_count} samples` : "not trained yet"}
        </span>
        <span class="tag">updated ${gesture.updated_at}</span>
      </div>
      <div class="actions">
        <button class="small primary" data-action="train">
          ${trained ? "Re-train" : "Train"}
        </button>
        <button class="small" data-action="edit">Rename</button>
        <button class="small danger" data-action="delete">Delete</button>
      </div>
    `;

    item.querySelector('[data-action="train"]').addEventListener("click", () =>
      openTraining(gesture)
    );
    item.querySelector('[data-action="edit"]').addEventListener("click", () =>
      openEditor(gesture)
    );
    item.querySelector('[data-action="delete"]').addEventListener("click", () =>
      removeGesture(gesture)
    );

    listElement.appendChild(item);
  }
}

async function reload() {
  try {
    gestures = await api.listCustom();
    render();
  } catch (error) {
    toast(`Could not load gestures: ${error.message}`, true);
  }
}

async function removeGesture(gesture) {
  if (!confirm(`Delete "${gesture.name}" and its ${gesture.sample_count} samples?`)) {
    return;
  }

  try {
    await api.deleteCustom(gesture.id);
    toast(`Deleted "${gesture.name}"`);
    await reload();
  } catch (error) {
    toast(error.message, true);
  }
}

// --- create / rename -------------------------------------------------------

const editModal = document.getElementById("edit-modal");
const editTitle = document.getElementById("edit-title");
const editName = document.getElementById("edit-name");
const editDescription = document.getElementById("edit-description");

let editing = null;

function openEditor(gesture) {
  editing = gesture;

  editTitle.textContent = gesture ? "Rename gesture" : "New gesture";
  editName.value = gesture ? gesture.name : "";
  editDescription.value = gesture ? gesture.description : "";

  editModal.classList.remove("hidden");
  editName.focus();
}

function closeEditor() {
  editModal.classList.add("hidden");
  editing = null;
}

document.getElementById("add").addEventListener("click", () => openEditor(null));
document.getElementById("refresh").addEventListener("click", reload);
document.getElementById("edit-cancel").addEventListener("click", closeEditor);

document.getElementById("edit-save").addEventListener("click", async () => {
  const name = editName.value.trim();

  if (!name) {
    toast("Name must not be empty", true);
    return;
  }

  const payload = { name, description: editDescription.value.trim() };

  try {
    if (editing) {
      await api.updateCustom(editing.id, payload);
      toast("Gesture updated");
    } else {
      await api.createCustom(payload);
      toast("Gesture created — train it next");
    }

    closeEditor();
    await reload();
  } catch (error) {
    toast(error.message, true);
  }
});

editName.addEventListener("keydown", (event) => {
  if (event.key === "Enter") document.getElementById("edit-save").click();
});

// --- training --------------------------------------------------------------

const trainModal = document.getElementById("train-modal");
const trainTitle = document.getElementById("train-title");
const trainFrame = document.getElementById("train-frame");
const trainBadge = document.getElementById("train-badge");
const trainHand = document.getElementById("train-hand");
const trainShots = document.getElementById("train-shots");
const trainOverlay = document.getElementById("train-overlay");
const trainCountdown = document.getElementById("train-countdown");
const trainOverlayText = document.getElementById("train-overlay-text");
const captureButton = document.getElementById("train-capture");
const autoButton = document.getElementById("train-auto");

let training = null;
let latestLandmarks = null;
let captured = [];
let autoRunning = false;

const trainCamera = new GestureCamera(
  document.getElementById("train-video"),
  document.getElementById("train-canvas"),
  (result) => {
    latestLandmarks = result.landmarks?.[0] ? toRows(result.landmarks[0]) : null;

    const ready = Boolean(latestLandmarks);

    trainHand.textContent = ready ? "Hand detected" : "No hand detected";
    trainHand.classList.toggle("warn", !ready);
    captureButton.disabled = !ready || captured.length >= REQUIRED_SAMPLES;
  }
);

function renderShots() {
  trainShots.innerHTML = "";

  for (let index = 0; index < REQUIRED_SAMPLES; index += 1) {
    const slot = document.createElement("div");
    const sample = captured[index];

    slot.className = sample ? "shot filled" : "shot empty";

    if (sample) {
      const canvas = document.createElement("canvas");

      canvas.width = 120;
      canvas.height = 120;
      slot.appendChild(canvas);
      drawPose(canvas, sample);

      const label = document.createElement("span");
      label.className = "index";
      label.textContent = index + 1;
      slot.appendChild(label);
    } else {
      slot.textContent = index + 1;
    }

    trainShots.appendChild(slot);
  }

  const complete = captured.length >= REQUIRED_SAMPLES;

  document.getElementById("train-save").disabled = !complete;
  trainBadge.textContent = complete
    ? "All 10 positions captured"
    : `${captured.length} / ${REQUIRED_SAMPLES} captured`;
  trainBadge.classList.toggle("hit", complete);
  autoButton.disabled = complete || autoRunning;
}

function capture() {
  if (!latestLandmarks || captured.length >= REQUIRED_SAMPLES) return false;

  captured.push(latestLandmarks);
  renderShots();

  // Brief green flash so each capture is visible.
  trainFrame.classList.add("hit");
  setTimeout(() => trainFrame.classList.remove("hit"), 220);

  return true;
}

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function autoCapture() {
  if (autoRunning) return;

  autoRunning = true;
  autoButton.disabled = true;
  trainOverlay.classList.remove("hidden");

  try {
    while (captured.length < REQUIRED_SAMPLES && trainCamera.isRunning) {
      trainOverlayText.textContent = `Position ${captured.length + 1} of ${REQUIRED_SAMPLES} — vary the angle slightly`;

      for (let count = 3; count > 0; count -= 1) {
        trainCountdown.textContent = count;
        await wait(700);
      }

      trainCountdown.textContent = "📸";
      trainOverlay.classList.add("hidden");

      await wait(120);

      if (!capture()) {
        trainOverlayText.textContent = "No hand detected — hold it in view";
      }

      trainOverlay.classList.remove("hidden");
      await wait(350);
    }
  } finally {
    autoRunning = false;
    trainOverlay.classList.add("hidden");
    renderShots();
  }
}

async function openTraining(gesture) {
  training = gesture;
  captured = [];
  latestLandmarks = null;

  trainTitle.textContent = `Train "${gesture.name}" — ${REQUIRED_SAMPLES} positions`;
  trainModal.classList.remove("hidden");
  renderShots();

  trainBadge.textContent = "Starting camera…";

  try {
    await trainCamera.start();
    trainBadge.textContent = `0 / ${REQUIRED_SAMPLES} captured`;
  } catch (error) {
    trainBadge.textContent = `Camera unavailable: ${error.message}`;
    toast("Could not start the camera", true);
  }
}

function closeTraining() {
  autoRunning = false;
  trainCamera.stop();
  trainModal.classList.add("hidden");
  trainOverlay.classList.add("hidden");
  trainFrame.classList.remove("hit");

  training = null;
  captured = [];
  latestLandmarks = null;
}

captureButton.addEventListener("click", capture);
autoButton.addEventListener("click", autoCapture);
document.getElementById("train-cancel").addEventListener("click", closeTraining);

document.getElementById("train-reset").addEventListener("click", () => {
  captured = [];
  renderShots();
});

document.getElementById("train-save").addEventListener("click", async () => {
  if (captured.length < REQUIRED_SAMPLES) return;

  try {
    await api.saveSamples(training.id, captured);
    toast(`Saved ${REQUIRED_SAMPLES} positions for "${training.name}"`);

    closeTraining();
    await reload();
  } catch (error) {
    toast(error.message, true);
  }
});

// SPACE captures, like train.py did.
document.addEventListener("keydown", (event) => {
  if (trainModal.classList.contains("hidden")) return;

  if (event.code === "Space") {
    event.preventDefault();
    capture();
  } else if (event.key === "Escape") {
    closeTraining();
  }
});

window.addEventListener("pagehide", () => trainCamera.stop());

reload();
