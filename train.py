import cv2
import mediapipe as mp
import csv
import os


# Gesto, které právě sbíráme
gesture_name = "Closed_Fist"

# Název CSV souboru
csv_file = "gestures.csv"


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

camera = cv2.VideoCapture(0)


# Vytvoření hlavičky CSV
if not os.path.exists(csv_file):
    header = ["gesture"]

    for i in range(21):
        header.extend([
            f"x{i}",
            f"y{i}",
            f"z{i}"
        ])

    with open(csv_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)


while True:
    success, frame = camera.read()

    if not success:
        print("Could read image from camera.")
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]

        mp_drawing.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

    cv2.imshow("Hand tracking", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(" "):

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]

            row = [gesture_name]

            for landmark in hand.landmark:
                row.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            with open(csv_file, "a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(row)

            print(f"Gesture saved: {gesture_name}")

        else:
            print("Hand was not detected..")

    if key == ord("q"):
        break


camera.release()
cv2.destroyAllWindows()
