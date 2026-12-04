
import cv2
import mediapipe as mp
import os
import time

print("Starting SignSpeak AI Hand Detection...")

# Locate the MediaPipe model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("hand_landmarker.task not found!")

# Open webcam using the working MJPG configuration
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam!")

print("Camera connected!")

# MediaPipe Tasks API
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)

# Hand landmark connections
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

start_time = time.perf_counter()

try:
    with HandLandmarker.create_from_options(options) as landmarker:

        print("MediaPipe started!")
        print("Show your hand to the camera.")
        print("Press Q to exit.")

        while True:
            success, frame = cap.read()

            if not success:
                print("Could not capture frame.")
                break

            # Mirror webcam
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            # Detect hands
            results = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            hand_count = 0

            if results.hand_landmarks:

                for hand_landmarks in results.hand_landmarks:

                    hand_count += 1
                    points = []

                    # Convert normalized coordinates to pixels
                    for landmark in hand_landmarks:

                        x = int(landmark.x * frame.shape[1])
                        y = int(landmark.y * frame.shape[0])

                        points.append((x, y))

                    # Draw connections
                    for connection in CONNECTIONS:

                        start = points[connection[0]]
                        end = points[connection[1]]

                        cv2.line(
                            frame,
                            start,
                            end,
                            (0, 255, 0),
                            3
                        )

                    # Draw 21 landmarks
                    for point in points:

                        cv2.circle(
                            frame,
                            point,
                            6,
                            (0, 0, 255),
                            -1
                        )

            # Display hand count
            cv2.putText(
                frame,
                f"Hands Detected: {hand_count}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2
            )

            cv2.imshow(
                "SignSpeak AI - Hand Detection",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("SignSpeak AI stopped.")
