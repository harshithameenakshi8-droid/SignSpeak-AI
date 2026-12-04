
import cv2
import mediapipe as mp
import os
import csv
import time

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
CSV_PATH = os.path.join(DATASET_DIR, "landmarks.csv")

os.makedirs(DATASET_DIR, exist_ok=True)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("hand_landmarker.task not found!")

# CSV setup
columns = ["label"] + [f"f{i}" for i in range(63)]

if not os.path.exists(CSV_PATH):
    with open(CSV_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)

# Count existing samples
sample_counts = {}

with open(CSV_PATH, "r", newline="") as file:
    reader = csv.reader(file)
    next(reader, None)

    for row in reader:
        if row:
            label = row[0]
            sample_counts[label] = sample_counts.get(label, 0) + 1

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def extract_features(hand_landmarks):
    # Make coordinates relative to the wrist
    wrist = hand_landmarks[0]

    points = []

    for landmark in hand_landmarks:
        x = landmark.x - wrist.x
        y = landmark.y - wrist.y
        z = landmark.z - wrist.z

        points.append([x, y, z])

    # Scale normalisation
    scale = max(
        (x*x + y*y + z*z) ** 0.5
        for x, y, z in points
    )

    if scale == 0:
        return None

    features = []

    for point in points:
        features.extend(value / scale for value in point)

    return features


# Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam!")

print("\nSignSpeak AI - Dataset Collection")
print("Press A-Z to select a sign label.")
print("Press SPACE to save a sample.")
print("Press Q to quit.\n")

current_label = None
start_time = time.perf_counter()

try:
    with HandLandmarker.create_from_options(options) as landmarker:

        while True:
            success, frame = cap.read()

            if not success:
                print("Camera frame failed!")
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(
                (time.perf_counter() - start_time) * 1000
            )

            results = landmarker.detect_for_video(
                mp_image, timestamp
            )

            detected_landmarks = None

            if results.hand_landmarks:
                detected_landmarks = results.hand_landmarks[0]

                points = []

                for landmark in detected_landmarks:
                    x = int(landmark.x * frame.shape[1])
                    y = int(landmark.y * frame.shape[0])
                    points.append((x, y))

                # Draw hand connections
                for start, end in CONNECTIONS:
                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (0, 255, 0),
                        3
                    )

                # Draw landmarks
                for point in points:
                    cv2.circle(
                        frame,
                        point,
                        6,
                        (0, 0, 255),
                        -1
                    )

            count = sample_counts.get(current_label, 0)

            cv2.putText(
                frame,
                f"Selected Sign: {current_label or 'NONE'}",
                (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Samples: {count}",
                (25, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            status = (
                "Hand Detected" if detected_landmarks
                else "Show your hand"
            )

            cv2.putText(
                frame,
                status,
                (25, 135),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "A-Z: Select Label | SPACE: Save | Q: Quit",
                (25, frame.shape[0] - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.imshow("SignSpeak AI - Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF

            # Select alphabet label
            if ord("a") <= key <= ord("z"):
                current_label = chr(key).upper()
                print(f"Selected label: {current_label}")

            # Save sample
            elif key == ord(" "):

                if current_label is None:
                    print("Select a letter first!")
                    continue

                if detected_landmarks is None:
                    print("No hand detected. Try again!")
                    continue

                features = extract_features(detected_landmarks)

                if features is None:
                    print("Invalid hand landmarks!")
                    continue

                with open(CSV_PATH, "a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([current_label] + features)

                sample_counts[current_label] = (
                    sample_counts.get(current_label, 0) + 1
                )

                print(
                    f"{current_label}: "
                    f"{sample_counts[current_label]} samples saved!"
                )

            elif key == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("\nDataset collection stopped.")
print("Dataset saved at:", CSV_PATH)
