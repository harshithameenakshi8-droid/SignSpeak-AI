
import os
import time
import pickle
from collections import Counter, deque

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    RTCConfiguration,
)
import av

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="SignSpeak AI",
    page_icon="🤟",
    layout="wide"
)

st.title("🤟 SignSpeak AI")
st.subheader("Real-Time Sign Language Recognition")
st.write("Convert hand gestures into text using AI.")

# =========================================
# LOAD TRAINED MODEL
# =========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "hand_sign_model.pkl"
)

TASK_PATH = os.path.join(
    BASE_DIR, "hand_landmarker.task"
)

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

@st.cache_resource
def create_landmarker():
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=TASK_PATH
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1
    )

    return mp.tasks.vision.HandLandmarker.create_from_options(
        options
    )

try:
    model = load_model()
    landmarker = create_landmarker()

    X_train = np.asarray(model["X"])
    y_train = np.asarray(model["y"])
    K = int(model["k"])

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# =========================================
# FEATURE EXTRACTION
# =========================================

def extract_features(hand_landmarks):

    points = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
        dtype=np.float32
    )

    points = points - points[0]

    scale = np.max(
        np.linalg.norm(points, axis=1)
    )

    if scale > 0:
        points = points / scale

    return points.flatten()

# =========================================
# KNN PREDICTION
# =========================================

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

    score = round((count / K) * 100)

    return letter, score

# =========================================
# VIDEO PROCESSOR
# =========================================

class SignSpeakProcessor(VideoProcessorBase):

    def __init__(self):

        self.history = deque(maxlen=12)
        self.stable_letter = ""
        self.last_timestamp = 0
        self.latest_letter = "..."
        self.latest_score = 0
        self.last_detection = time.monotonic()

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        image = cv2.flip(image, 1)

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            int(time.monotonic() * 1000),
            self.last_timestamp + 1
        )

        self.last_timestamp = timestamp

        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        if result.hand_landmarks:

            landmarks = result.hand_landmarks[0]

            features = extract_features(landmarks)

            letter, score = predict(features)

            self.history.append(letter)

            self.last_detection = time.monotonic()

            if len(self.history) >= 8:

                counts = Counter(self.history)

                common, frequency = counts.most_common(1)[0]

                if frequency >= 8:
                    self.stable_letter = common

            self.latest_letter = (
                self.stable_letter or "..."
            )

            self.latest_score = score

            height, width = image.shape[:2]

            for lm in landmarks:

                x = int(lm.x * width)
                y = int(lm.y * height)

                cv2.circle(
                    image,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            cv2.putText(
                image,
                f"Prediction: {self.latest_letter}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                f"Match Score: {score}%",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

        else:

            if time.monotonic() - self.last_detection > 0.5:
                self.history.clear()
                self.stable_letter = ""
                self.latest_letter = "..."
                self.latest_score = 0

            cv2.putText(
                image,
                "Show your hand",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )

# =========================================
# SESSION STATE
# =========================================

if "sentence" not in st.session_state:
    st.session_state.sentence = ""

# =========================================
# CAMERA
# =========================================

st.markdown("---")
st.markdown("### 📷 Live Hand Recognition")

ctx = webrtc_streamer(
    key="signspeak-camera",
    video_processor_factory=SignSpeakProcessor,
    rtc_configuration=RTCConfiguration({
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    }),
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

if ctx.state.playing and ctx.video_processor:

    processor = ctx.video_processor

    st.markdown("### Current Prediction")

    st.metric(
        "Recognised Letter",
        processor.latest_letter
    )

    st.metric(
        "Match Score",
        f"{processor.latest_score}%"
    )

    if st.button("➕ Add Recognised Letter"):
        letter = processor.stable_letter

        if letter:
            st.session_state.sentence += letter
            st.rerun()

# =========================================
# SENTENCE BUILDER
# =========================================

st.markdown("---")
st.markdown("### ✍️ Sentence Builder")

st.text_area(
    "Your sentence",
    key="sentence",
    height=120
)

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Add Space"):
        st.session_state.sentence += " "
        st.rerun()

with col2:
    if st.button("Delete"):
        st.session_state.sentence = (
            st.session_state.sentence[:-1]
        )
        st.rerun()

with col3:
    if st.button("Clear"):
        st.session_state.sentence = ""
        st.rerun()

# =========================================
# BROWSER TEXT TO SPEECH
# =========================================

st.markdown("### 🔊 Text to Speech")

if st.button("Speak Complete Sentence"):

    text = st.session_state.sentence

    if text.strip():

        import json

        safe_text = json.dumps(text)

        st.components.v1.html(
            f"""
            <script>
            const text = {safe_text};
            const speech = new SpeechSynthesisUtterance(text);
            speech.rate = 1;
            window.speechSynthesis.cancel();
            window.speechSynthesis.speak(speech);
            </script>
            """,
            height=0
        )

    else:
        st.warning("Please add some letters first.")

st.markdown("---")
st.caption(
    "SignSpeak AI | Python • MediaPipe • OpenCV • KNN"
)
