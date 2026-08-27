import cv2
import mediapipe as mp


MODEL_PATH = "gesture_recognizer.task"

mp_vision = mp.tasks.vision
BaseOptions = mp.tasks.BaseOptions


options = mp_vision.GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=1,
)

recognizer = mp_vision.GestureRecognizer.create_from_options(options)

camera = cv2.VideoCapture(0)

frame_number = 0


while True:
    success, frame = camera.read()

    if not success:
        print("Could not read from camera.")
        break

    # OpenCV: BGR
    # MediaPipe: RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=frame_rgb
    )

    # VIDEO mode requires a monotonically increasing timestamp
    timestamp_ms = frame_number * 33
    frame_number += 1

    result = recognizer.recognize_for_video(
        image,
        timestamp_ms
    )

    if result.gestures:
        gesture = result.gestures[0][0]

        print(
            gesture.category_name,
            gesture.score
        )

    cv2.imshow("Gesture recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


camera.release()
cv2.destroyAllWindows()