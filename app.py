
import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
import time
import pyttsx3

from collections import deque, Counter

# =====================================
# 1. LOAD MODEL
# =====================================

MODEL_PATH = "models/hand_sign_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Trained model not found!")

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

X_train = model["X"]
y_train = model["y"]
K = model["k"]

print("Model loaded successfully!")


# =====================================
# 2. TEXT TO SPEECH SETUP
# =====================================

engine = pyttsx3.init()
engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)

def speak_sentence(text):

    if not text.strip():
        print("No sentence to speak!")
        return

    print("Speaking:", text)

    engine.say(text)
    engine.runAndWait()


# =====================================
# 3. MEDIAPIPE SETUP
# =====================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)


# =====================================
# 4. FEATURE EXTRACTION
# =====================================

def extract_features(hand_landmarks):

    points = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
        dtype=np.float32
    )

    points = points - points[0]

    scale = np.max(np.linalg.norm(points, axis=1))

    if scale > 0:
        points = points / scale

    return points.flatten()


# =====================================
# 5. KNN PREDICTION
# =====================================

def predict(features):

    distances = np.linalg.norm(
        X_train - features,
        axis=1
    )

    nearest = np.argsort(distances)[:K]

    votes = Counter(
        str(y_train[index]) for index in nearest
    )

    letter, count = votes.most_common(1)[0]

    match_score = round((count / K) * 100)

    return letter, match_score


# =====================================
# 6. STABLE PREDICTION
# =====================================

prediction_history = deque(maxlen=12)
stable_letter = ""

def get_stable_prediction(letter):

    global stable_letter

    prediction_history.append(letter)

    if len(prediction_history) < 8:
        return "..."

    counts = Counter(prediction_history)

    most_common, frequency = counts.most_common(1)[0]

    if frequency >= 8:
        stable_letter = most_common

    return stable_letter if stable_letter else "..."


# =====================================
# 7. SENTENCE BUILDER
# =====================================

sentence = ""

def add_letter(letter):

    global sentence

    if letter and letter != "...":
        sentence += letter


def add_space():

    global sentence

    if sentence and not sentence.endswith(" "):
        sentence += " "


def delete_character():

    global sentence

    sentence = sentence[:-1]


def clear_sentence():

    global sentence

    sentence = ""


# =====================================
# 8. SENTENCE DISPLAY
# =====================================

def draw_sentence(frame):

    display_text = sentence if sentence else "(Your sentence appears here)"

    words = display_text.split(" ")
    lines = []
    current_line = ""

    for word in words:

        test_line = current_line + (" " if current_line else "") + word

        if len(test_line) > 35 and current_line:
            lines.append(current_line)
            current_line = word
        else:
            current_line = test_line

    if current_line:
        lines.append(current_line)

    cv2.rectangle(
        frame,
        (10, 550),
        (1270, 710),
        (35, 35, 35),
        -1
    )

    cv2.putText(
        frame,
        "YOUR SENTENCE:",
        (30, 585),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    for i, line in enumerate(lines[:3]):

        cv2.putText(
            frame,
            line,
            (30, 630 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )


# =====================================
# 9. WEBCAM
# =====================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam!")

print("\n========== SIGNSPEAK AI ==========")
print("A         - Add letter")
print("SPACE     - Add space")
print("BACKSPACE - Delete")
print("C         - Clear sentence")
print("T         - Speak sentence")
print("Q         - Quit")
print("=================================")


# =====================================
# 10. LIVE RECOGNITION
# =====================================

last_timestamp = 0

try:

    with HandLandmarker.create_from_options(options) as landmarker:

        while True:

            success, frame = cap.read()

            if not success:
                print("Camera frame unavailable!")
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(time.monotonic() * 1000)

            timestamp = max(
                timestamp,
                last_timestamp + 1
            )

            last_timestamp = timestamp

            result = landmarker.detect_for_video(
                mp_image,
                timestamp
            )

            if result.hand_landmarks:

                landmarks = result.hand_landmarks[0]

                features = extract_features(landmarks)

                current_letter, match_score = predict(features)

                display_letter = get_stable_prediction(
                    current_letter
                )

                for lm in landmarks:

                    x = int(lm.x * frame.shape[1])
                    y = int(lm.y * frame.shape[0])

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1
                    )

                cv2.putText(
                    frame,
                    "Prediction: " + display_letter,
                    (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 0),
                    3
                )

                cv2.putText(
                    frame,
                    "Raw: " + current_letter,
                    (30, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Match Score: {match_score}%",
                    (30, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2
                )

            else:

                prediction_history.clear()
                stable_letter = ""

                cv2.putText(
                    frame,
                    "Show your hand",
                    (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            cv2.putText(
                frame,
                "A:Add SPACE:Space BACKSPACE:Delete C:Clear T:Speak Q:Quit",
                (20, 510),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            draw_sentence(frame)

            cv2.imshow(
                "SignSpeak AI - Speech Enabled",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("a"):
                add_letter(stable_letter)
                print("Sentence:", sentence)

            elif key == 32:
                add_space()
                print("Sentence:", sentence)

            elif key == 8 or key == 127:
                delete_character()
                print("Sentence:", sentence)

            elif key == ord("c"):
                clear_sentence()
                print("Sentence cleared!")

            elif key == ord("t"):
                speak_sentence(sentence)

finally:

    cap.release()
    cv2.destroyAllWindows()
    engine.stop()

print("Final sentence:", sentence)
print("SignSpeak AI stopped!")
