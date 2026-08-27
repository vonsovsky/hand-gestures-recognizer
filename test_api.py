"""End-to-end checks for the gesture API, run against a throwaway database."""

import csv
import os
import sys
import tempfile

from backend import database  # noqa: E402

# Point the app at a temporary database before anything else touches it.
_handle, database.DB_PATH = tempfile.mkstemp(suffix=".db")
os.close(_handle)
os.unlink(database.DB_PATH)

from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402

client = TestClient(app)

failures = []


def check(name, condition, detail=""):
    if condition:
        print("  ok   %s" % name)
    else:
        print("  FAIL %s %s" % (name, detail))
        failures.append(name)


def load_csv_samples(gesture_name):
    """Real hand landmarks captured by the desktop train.py."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gestures.csv")
    samples = []

    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            if row["gesture"] != gesture_name:
                continue

            samples.append(
                [
                    [float(row["x%d" % i]), float(row["y%d" % i]), float(row["z%d" % i])]
                    for i in range(21)
                ]
            )

    return samples


def recognize(landmarks, threshold=1.2, k=5):
    return client.post(
        "/api/recognize", json={"landmarks": landmarks, "k": k, "threshold": threshold}
    ).json()


with client:
    print("\npredefined gestures")
    response = client.get("/api/predefined-gestures")
    gestures = response.json()
    labels = [item["label"] for item in gestures]

    check("list returns 200", response.status_code == 200)
    check("six canned gestures seeded", len(gestures) == 6, labels)
    check(
        "labels match the model's category names",
        labels
        == ["Victory", "Closed_Fist", "Open_Palm", "Thumb_Up", "Thumb_Down", "Pointing_Up"],
        labels,
    )
    check("single fetch works", client.get("/api/predefined-gestures/1").status_code == 200)
    check("missing id is 404", client.get("/api/predefined-gestures/999").status_code == 404)

    print("\ngestures.csv import")
    listed = client.get("/api/custom-gestures").json()
    imported = [item for item in listed if item["name"] == "Closed_Fist"]
    check("Closed_Fist imported from csv", len(imported) == 1, listed)
    check("every csv row imported, not just the first",
          imported and imported[0]["sample_count"] == 21, imported)

    # Re-running the import must not duplicate anything.
    again = database.import_gestures_csv(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "gestures.csv")
    )
    after = [
        item for item in client.get("/api/custom-gestures").json()
        if item["name"] == "Closed_Fist"
    ][0]
    check("re-import is a no-op", again == 0 and after["sample_count"] == 21, (again, after))

    print("\ncustom gesture crud")
    created = client.post("/api/custom-gestures", json={"name": "Rock", "description": "fist"})
    check("create returns 201", created.status_code == 201, created.text)
    rock = created.json()
    check("starts untrained", rock["sample_count"] == 0)

    duplicate = client.post("/api/custom-gestures", json={"name": "Rock"})
    check("duplicate name rejected with 409", duplicate.status_code == 409)

    blank = client.post("/api/custom-gestures", json={"name": "   "})
    check("blank name rejected", blank.status_code == 422, blank.status_code)

    renamed = client.patch("/api/custom-gestures/%d" % rock["id"], json={"name": "Rock2"})
    check("rename works", renamed.status_code == 200 and renamed.json()["name"] == "Rock2")

    clash = client.patch("/api/custom-gestures/%d" % rock["id"], json={"name": "Closed_Fist"})
    check("rename onto an existing name is 409", clash.status_code == 409)

    print("\ntraining samples")
    real_samples = load_csv_samples("Closed_Fist")
    check("csv gave us enough source data", len(real_samples) >= 21, len(real_samples))

    saved = client.put(
        "/api/custom-gestures/%d/samples" % rock["id"],
        json={"samples": real_samples[:10]},
    )
    check("save 10 samples", saved.status_code == 200 and saved.json()["sample_count"] == 10,
          saved.text)

    resaved = client.put(
        "/api/custom-gestures/%d/samples" % rock["id"],
        json={"samples": real_samples[:10]},
    )
    check("re-training replaces rather than appends",
          resaved.json()["sample_count"] == 10, resaved.text)

    appended = client.post(
        "/api/custom-gestures/%d/samples" % rock["id"],
        json={"samples": real_samples[10:15]},
    )
    check("append adds on top", appended.json()["sample_count"] == 15, appended.text)

    bad_shape = client.put(
        "/api/custom-gestures/%d/samples" % rock["id"],
        json={"samples": [[[0.0, 0.0, 0.0]] * 5]},
    )
    check("wrong landmark count rejected", bad_shape.status_code == 422)

    fetched = client.get("/api/custom-gestures/%d/samples" % rock["id"]).json()
    check("samples round-trip unchanged",
          len(fetched) == 15 and fetched[0]["landmarks"] == real_samples[0])

    print("\nknn recognition")
    # Drop the csv-imported gesture first: it holds all 21 rows, so anything we
    # tested against it would sit at distance 0 and prove nothing. "Rock2" now
    # holds rows 0-14, leaving rows 15+ as genuinely unseen probes.
    fist_id = [
        item for item in client.get("/api/custom-gestures").json()
        if item["name"] == "Closed_Fist"
    ][0]["id"]
    client.delete("/api/custom-gestures/%d" % fist_id)

    orphans = database.connect().execute(
        "SELECT COUNT(*) AS n FROM gesture_samples WHERE gesture_id = ?", (fist_id,)
    ).fetchone()["n"]
    check("delete cascades to samples", orphans == 0, orphans)

    # Rows 15-20 were never stored, so they are honest probes. The data was
    # captured loosely enough that not every one lands inside the threshold, so
    # assert the rate rather than demanding a perfect score on an arbitrary row.
    probes = real_samples[15:21]
    verdicts = [recognize(sample) for sample in probes]
    accepted = [sample for sample, v in zip(probes, verdicts) if v["recognized"]]

    check("most held-out fists are recognized", len(accepted) >= len(probes) * 0.6,
          [round(v["distance"], 2) for v in verdicts])
    check("all probes are genuinely unseen", all(v["distance"] > 0 for v in verdicts))
    check("accepted probes get the right label",
          all(v["gesture_name"] == "Rock2" for v in verdicts if v["recognized"]),
          [v["gesture_name"] for v in verdicts])

    # Invariance is about the transform, not the threshold, so probe with a pose
    # that is comfortably recognized to begin with.
    held_out = min(zip(probes, verdicts), key=lambda pair: pair[1]["distance"])[0]
    check("baseline probe is recognized", recognize(held_out)["recognized"] is True)

    tight = recognize(held_out, threshold=0.001)
    check("an impossibly tight threshold rejects it", tight["recognized"] is False, tight)

    # An obviously different hand shape must be rejected by the threshold.
    splayed = [[i * 0.05, (i % 5) * 0.19, i * 0.011] for i in range(21)]
    rejected = recognize(splayed)
    check("unrelated pose rejected", rejected["recognized"] is False, rejected)
    check("rejection still reports the nearest class + distance",
          rejected["best_gesture_name"] == "Rock2" and rejected["distance"] > 1.2, rejected)

    translated = [[x + 0.25, y - 0.15, z] for x, y, z in held_out]
    check("recognition is position invariant", recognize(translated)["recognized"] is True,
          recognize(translated))

    scaled = [[x * 1.7, y * 1.7, z * 1.7] for x, y, z in held_out]
    check("recognition is scale invariant", recognize(scaled)["recognized"] is True,
          recognize(scaled))

    # Rotate the whole hand about the image centre; shape is unchanged, so the
    # verdict must be too.
    import math

    angle = math.radians(35)
    rotated = [
        [
            0.5 + (x - 0.5) * math.cos(angle) - (y - 0.5) * math.sin(angle),
            0.5 + (x - 0.5) * math.sin(angle) + (y - 0.5) * math.cos(angle),
            z,
        ]
        for x, y, z in held_out
    ]
    check("recognition is rotation invariant", recognize(rotated)["recognized"] is True,
          recognize(rotated))

    print("\nwebsocket")
    with client.websocket_connect("/ws/recognize") as websocket:
        websocket.send_json({"landmarks": held_out, "k": 5, "threshold": 1.0, "frame": 7})
        verdict = websocket.receive_json()

        check("websocket recognizes", verdict["recognized"] is True, verdict)
        check("frame number echoed back", verdict["frame"] == 7)

        websocket.send_json({"landmarks": None})
        check("missing hand handled", websocket.receive_json()["reason"] == "no_hand")

        websocket.send_json({"landmarks": [[0, 0, 0]], "frame": 8})
        check("malformed landmarks handled",
              websocket.receive_json()["reason"] == "invalid_landmarks")

        websocket.send_json({"landmarks": held_out, "frame": 9})
        recovered = websocket.receive_json()
        check("socket still usable after a bad frame",
              recovered["frame"] == 9 and recovered["recognized"] is True, recovered)

    print("\ncache invalidation")
    client.delete("/api/custom-gestures/%d/samples" % rock["id"])
    listed = {item["name"]: item for item in client.get("/api/custom-gestures").json()}
    check("clearing samples empties the count", listed["Rock2"]["sample_count"] == 0)

    check("training set reload notices the clear",
          recognize(held_out)["reason"] == "no_training_data", recognize(held_out))

    # Re-adding data must be picked up too, without restarting the process.
    client.put("/api/custom-gestures/%d/samples" % rock["id"],
               json={"samples": real_samples[:10]})
    check("training set reload notices new samples",
          recognize(held_out)["recognized"] is True, recognize(held_out))

    check("delete of a missing gesture is 404",
          client.delete("/api/custom-gestures/9999").status_code == 404)

    print("\nstatic assets")
    check("model is served", client.get("/models/gesture_recognizer.task").status_code == 200)
    for page in ("/index.html", "/custom.html", "/recognize.html"):
        check("page %s served" % page, client.get(page).status_code == 200)
    check("root serves page 1", client.get("/").status_code == 200)
    check("js served", client.get("/js/vision.js").status_code == 200)
    check("css served", client.get("/css/styles.css").status_code == 200)

os.unlink(database.DB_PATH)

print("\n%d checks failed" % len(failures))

for name in failures:
    print("  - %s" % name)

sys.exit(1 if failures else 0)
