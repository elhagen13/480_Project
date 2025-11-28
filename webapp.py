import os

# CRITICAL: Set these BEFORE importing anything else
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['KMP_INIT_AT_FORK'] = 'FALSE'

import streamlit as st
import numpy as np
from PIL import Image
import cv2
import tempfile
import time
import base64

# Try to import TensorFlow safely
try:
    import tensorflow as tf
except Exception as e:
    tf = None
    TF_IMPORT_ERROR = e
else:
    TF_IMPORT_ERROR = None

# Configure TensorFlow threading (helps with lag on low-end devices)
if tf is not None and hasattr(tf, "config") and hasattr(tf.config, "threading"):
    try:
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(1)
    except Exception:
        # If anything goes wrong, just skip tuning threads
        pass

# Optional: MediaPipe for hand detection
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    mp = None
    MEDIAPIPE_AVAILABLE = False

# Optional: Text-to-speech
try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False

# Optional: streamlit-webrtc for webcam
try:
    from streamlit_webrtc import (
        webrtc_streamer,
        WebRtcMode,
        RTCConfiguration,
        VideoProcessorBase,
    )
    import av

    WEBRTC_AVAILABLE = True
except ImportError:
    webrtc_streamer = WebRtcMode = RTCConfiguration = VideoProcessorBase = None
    av = None
    WEBRTC_AVAILABLE = False

# WebRTC config (public STUN server)
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# Page configuration
st.set_page_config(
    page_title="ASL Sign Recognition",
    page_icon="🤟",
    layout="centered"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 0.5rem;
        font-size: 1.1rem;
        border-radius: 8px;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 12px;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    .low-confidence {
        color: #b22222;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)


# -----------------------------
# Model loading
# -----------------------------
@st.cache_resource
def load_model():
    """Load the trained model and class labels."""
    if tf is None:
        st.error(
            "TensorFlow could not be imported.\n\n"
            f"Underlying error:\n`{TF_IMPORT_ERROR}`\n\n"
            "Make sure you have a compatible TensorFlow + protobuf installed in your virtualenv. "
            "From your venv, try:\n\n"
            "```bash\npip install --upgrade tensorflow protobuf\n```"
        )
        return None, None

    try:
        # Make sure training.py saves to this same filename
        model = tf.keras.models.load_model("asl_model.h5")
        class_labels = np.load("class_labels.npy", allow_pickle=True)
        return model, class_labels
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please train the model first using training.py (run_training.sh).")
        return None, None


# -----------------------------
# Image preprocessing utilities
# -----------------------------
def enhance_lighting(img_rgb: np.ndarray) -> np.ndarray:
    """
    Improve contrast / lighting using CLAHE on the luminance channel.
    Input and output are RGB images.
    """
    img_ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(img_ycrcb)
    # CLAHE for local contrast enhancement (helps poor lighting)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y_eq = clahe.apply(y)
    img_eq = cv2.merge((y_eq, cr, cb))
    img_rgb_eq = cv2.cvtColor(img_eq, cv2.COLOR_YCrCb2RGB)
    return img_rgb_eq


def detect_hand_region(img_rgb: np.ndarray, min_detection_confidence: float = 0.5):
    """
    Use MediaPipe to detect a single hand and return a cropped region around it.
    Returns:
        cropped_img (np.ndarray, RGB) or None if no hand detected.
    """
    if not MEDIAPIPE_AVAILABLE:
        return None

    h, w, _ = img_rgb.shape

    with mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=min_detection_confidence,
    ) as hands:
        results = hands.process(img_rgb)

        if not results.multi_hand_landmarks:
            return None

        hand_landmarks = results.multi_hand_landmarks[0]
        xs = [lm.x for lm in hand_landmarks.landmark]
        ys = [lm.y for lm in hand_landmarks.landmark]

        x_min = max(int(min(xs) * w) - 20, 0)
        x_max = min(int(max(xs) * w) + 20, w)
        y_min = max(int(min(ys) * h) - 20, 0)
        y_max = min(int(max(ys) * h) + 20, h)

        if x_max <= x_min or y_max <= y_min:
            return None

        cropped = img_rgb[y_min:y_max, x_min:x_max]
        return cropped


def preprocess_image_array(
    img_rgb: np.ndarray,
    use_mediapipe: bool = True,
    improve_lighting_flag: bool = True,
    img_size: int = 64,
):
    """
    Preprocess an RGB numpy image for prediction.
    Returns a batch of shape (1, img_size, img_size, 3) or None if no hand detected.
    """
    # MediaPipe hand detection & crop
    if use_mediapipe and MEDIAPIPE_AVAILABLE:
        cropped = detect_hand_region(img_rgb)
        if cropped is None:
            return None
        img_rgb = cropped

    # Improve lighting if requested
    if improve_lighting_flag:
        img_rgb = enhance_lighting(img_rgb)

    # Resize to model input size
    img_resized = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)

    # Normalize
    img_normalized = img_resized.astype("float32") / 255.0

    # Add batch dimension
    img_batch = np.expand_dims(img_normalized, axis=0)

    return img_batch


def preprocess_image(
    image: Image.Image,
    use_mediapipe: bool = True,
    improve_lighting_flag: bool = True,
    img_size: int = 64,
):
    """
    Preprocess the uploaded PIL image for prediction.
    """
    img_array = np.array(image.convert("RGB"))
    return preprocess_image_array(
        img_array,
        use_mediapipe=use_mediapipe,
        improve_lighting_flag=improve_lighting_flag,
        img_size=img_size,
    )


# -----------------------------
# Prediction & TTS
# -----------------------------
def predict_sign(
    model,
    image: Image.Image,
    class_labels,
    use_mediapipe: bool,
    improve_lighting_flag: bool,
):
    """
    Make prediction on the uploaded image.
    Returns (top_3_labels, top_3_probs, preprocessed_ok, hand_detected_flag)
    """
    processed_img = preprocess_image(
        image,
        use_mediapipe=use_mediapipe,
        improve_lighting_flag=improve_lighting_flag,
        img_size=64,
    )

    if processed_img is None:
        # Likely: no hand detected
        return None, None, False, False

    # Predict
    predictions = model.predict(processed_img, verbose=0)

    # Get top 3 predictions
    top_3_idx = np.argsort(predictions[0])[-3:][::-1]
    top_3_probs = predictions[0][top_3_idx]
    top_3_labels = [str(class_labels[idx]) for idx in top_3_idx]

    return top_3_labels, top_3_probs, True, True


def generate_tts_audio(letter: str):
    """
    Generate TTS audio saying the predicted letter.
    Returns path to a temporary mp3 file or None on failure.
    """
    if not GTTS_AVAILABLE:
        return None

    try:
        tts = gTTS(text=f"The predicted letter is {letter}", lang="en")
        tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tts.save(tmp_file.name)
        tmp_file.close()
        return tmp_file.name
    except Exception:
        return None


def save_user_sample(image: Image.Image, predicted_label: str, base_dir: str = "user_samples"):
    """
    Optionally save user-uploaded images and predictions for future re-training.
    This helps collect more diverse, real-world data.
    """
    try:
        label_dir = os.path.join(base_dir, predicted_label)
        os.makedirs(label_dir, exist_ok=True)
        filename = os.path.join(label_dir, f"sample_{int(time.time())}.png")
        image.convert("RGB").save(filename)
    except Exception:
        # Fail silently for now
        pass


# -----------------------------
# Webcam video processor
# -----------------------------
if WEBRTC_AVAILABLE:

    class ASLVideoProcessor(VideoProcessorBase):
        """
        Video processor for live webcam ASL recognition.
        Runs inference every `inference_interval` seconds and keeps
        the latest top-3 predictions and TTS audio path.
        """

        def __init__(self) -> None:
            self.model = None
            self.class_labels = None
            self.use_mediapipe = True
            self.improve_lighting_flag = True
            self.confidence_threshold = 0.5
            self.enable_tts = False
            self.inference_interval = 0.5  # seconds

            self.last_inference_time = 0.0
            self.last_prediction = None
            self.last_confidence = 0.0
            self.last_top3 = None
            self.hand_detected = False

            self.last_spoken_letter = None
            self.tts_audio_path = None

        def set_runtime_config(
            self,
            model,
            class_labels,
            use_mediapipe: bool,
            improve_lighting_flag: bool,
            confidence_threshold: float,
            enable_tts: bool,
            interval_ms: int,
        ):
            self.model = model
            self.class_labels = class_labels
            self.use_mediapipe = use_mediapipe
            self.improve_lighting_flag = improve_lighting_flag
            self.confidence_threshold = confidence_threshold
            self.enable_tts = enable_tts
            self.inference_interval = max(interval_ms / 1000.0, 0.1)

        def recv(self, frame):
            img_bgr = frame.to_ndarray(format="bgr24")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            now = time.time()

            if (
                self.model is not None
                and self.class_labels is not None
                and now - self.last_inference_time > self.inference_interval
            ):
                self.last_inference_time = now

                processed = preprocess_image_array(
                    img_rgb,
                    use_mediapipe=self.use_mediapipe,
                    improve_lighting_flag=self.improve_lighting_flag,
                    img_size=64,
                )

                if processed is None:
                    # No hand detected
                    self.hand_detected = False
                    self.last_top3 = None
                    self.last_prediction = None
                    self.last_confidence = 0.0
                else:
                    self.hand_detected = True
                    preds = self.model.predict(processed, verbose=0)
                    top_3_idx = np.argsort(preds[0])[-3:][::-1]
                    top_3_probs = preds[0][top_3_idx]
                    top_3_labels = [
                        str(self.class_labels[idx]) for idx in top_3_idx
                    ]
                    self.last_top3 = list(
                        zip(top_3_labels, [float(p) for p in top_3_probs])
                    )
                    self.last_prediction = top_3_labels[0]
                    self.last_confidence = float(top_3_probs[0])

                    # Handle TTS
                    if (
                        self.enable_tts
                        and self.last_confidence >= self.confidence_threshold
                    ):
                        if self.last_prediction != self.last_spoken_letter:
                            audio_path = generate_tts_audio(self.last_prediction)
                            if audio_path is not None:
                                self.tts_audio_path = audio_path
                                self.last_spoken_letter = self.last_prediction

            # Draw overlay
            overlay_text = ""
            color = (0, 255, 0)

            if not self.hand_detected:
                overlay_text = "No hand / unclear"
                color = (0, 0, 255)
            elif self.last_prediction is None:
                overlay_text = "Analyzing..."
                color = (0, 255, 255)
            else:
                overlay_text = f"{self.last_prediction} ({self.last_confidence*100:.1f}%)"
                if self.last_confidence < self.confidence_threshold:
                    color = (0, 255, 255)

            cv2.putText(
                img_bgr,
                overlay_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2,
            )

            return av.VideoFrame.from_ndarray(img_bgr, format="bgr24")


# -----------------------------
# Main Streamlit app
# -----------------------------
def main():
    st.title("🤟 ASL Sign Language Recognition")
    st.write(
        "Choose between **image upload** or **live webcam** to recognize ASL alphabet handshapes.\n\n"
        "This tool is designed as a practice aid for learners."
    )

    # Sidebar controls
    st.sidebar.header("Settings")

    # Input mode
    input_modes = ["Upload Image"]
    if WEBRTC_AVAILABLE:
        input_modes.append("Webcam (live)")
    mode = st.sidebar.radio("Input mode", input_modes, index=0)

    # MediaPipe toggle
    if MEDIAPIPE_AVAILABLE:
        use_mediapipe = st.sidebar.checkbox(
            "Use MediaPipe hand detection (recommended)",
            value=True,
            help="Automatically detect and crop the hand region. Helps avoid background misclassifications.",
        )
    else:
        use_mediapipe = False
        st.sidebar.warning(
            "MediaPipe is not installed. Install it with `pip install mediapipe` "
            "to enable hand detection and reduce background errors."
        )

    # Lighting enhancement toggle
    improve_lighting_flag = st.sidebar.checkbox(
        "Improve lighting / contrast",
        value=True,
        help="Applies local contrast enhancement to help in dim or uneven lighting.",
    )

    # Confidence threshold
    confidence_threshold = st.sidebar.slider(
        "Minimum confidence to trust prediction",
        min_value=0.01,
        max_value=0.99,
        value=0.5,
        step=0.01,
        help="If the model is less confident than this, you'll get a warning instead of a strong prediction.",
    )

    # TTS toggle
    if GTTS_AVAILABLE:
        enable_tts = st.sidebar.checkbox(
            "Enable text-to-speech for top prediction",
            value=False,
            help="Speak the predicted letter aloud.",
        )
    else:
        enable_tts = False
        st.sidebar.info(
            "Install gTTS with `pip install gTTS` to enable text-to-speech audio output."
        )

    # Collect data toggle (only relevant for upload mode)
    collect_samples = st.sidebar.checkbox(
        "Allow saving my uploaded images for future model improvement",
        value=False,
        help="Saves your uploaded image and predicted label to a local `user_samples/` folder.",
    )

    # Load model
    model, class_labels = load_model()
    if model is None:
        st.stop()

    # -----------------------------
    # Upload Image mode
    # -----------------------------
    if mode == "Upload Image":
        uploaded_file = st.file_uploader(
            "Choose an image of an ASL hand sign (A–Z)...",
            type=["jpg", "jpeg", "png"],
            help="Use a clear, well-lit image with your hand centered.",
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file)

            col1, col2 = st.columns([1, 1])

            with col1:
                st.subheader("Uploaded Image")
                st.image(image, use_container_width=True)

            with col2:
                st.subheader("Prediction")

                with st.spinner("Analyzing sign..."):
                    (
                        top_3_labels,
                        top_3_probs,
                        ok,
                        hand_detected,
                    ) = predict_sign(
                        model,
                        image,
                        class_labels,
                        use_mediapipe=use_mediapipe,
                        improve_lighting_flag=improve_lighting_flag,
                    )

                if not ok:
                    st.error(
                        "No hand detected. Please try again with your hand clearly visible."
                    )
                    st.info(
                        "Tips:\n"
                        "- Keep your hand centered in the frame\n"
                        "- Use a simple background\n"
                        "- Ensure your hand is fully visible\n"
                        "- Improve lighting if possible"
                    )
                else:
                    top_label = top_3_labels[0]
                    top_prob = float(top_3_probs[0])

                    st.markdown("### Best Guess:")

                    if top_prob < confidence_threshold:
                        st.markdown("# **?**")
                        st.progress(top_prob)
                        st.markdown(
                            f"<p class='low-confidence'>"
                            f"Low confidence ({top_prob * 100:.1f}%). The handshape or image may be unclear.</p>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(f"# **{top_label}**")
                        st.progress(top_prob)
                        st.write(f"Confidence: {top_prob * 100:.1f}%")

                        # Optional TTS audio (user will have to click play in upload mode)
                        if enable_tts:
                            audio_path = generate_tts_audio(top_label)
                            if audio_path is not None:
                                with open(audio_path, "rb") as f:
                                    audio_bytes = f.read()
                                st.audio(audio_bytes, format="audio/mp3")

                    st.markdown("---")
                    st.markdown("### Other Possibilities:")
                    for i in range(1, 3):
                        col_label, col_prob = st.columns([1, 2])
                        with col_label:
                            st.write(f"**{top_3_labels[i]}**")
                        with col_prob:
                            st.progress(float(top_3_probs[i]))
                            st.caption(f"{top_3_probs[i] * 100:.1f}%")

                    # Optional: save user sample
                    if collect_samples and top_prob >= confidence_threshold:
                        save_user_sample(image, top_label)

    # -----------------------------
    # Webcam mode
    # -----------------------------
    elif mode == "Webcam (live)":
        if not WEBRTC_AVAILABLE:
            st.error(
                "Webcam mode requires `streamlit-webrtc` and `av`.\n\n"
                "Install them in your venv:\n\n"
                "```bash\npip install streamlit-webrtc av\n```"
            )
            st.stop()

        st.markdown("### Webcam Feed")
        st.write(
            "Show your ASL handshape in front of the camera. The model will estimate the letter in real time."
        )

        # Inference interval (ms)
        interval_ms = st.sidebar.slider(
            "Webcam inference interval (ms)",
            min_value=100,
            max_value=2000,
            value=500,
            step=100,
            help="How often to run the model on incoming video frames.",
        )

        # Start WebRTC streamer
        webrtc_ctx = webrtc_streamer(
            key="asl-webcam",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": True, "audio": False},
            video_processor_factory=ASLVideoProcessor if WEBRTC_AVAILABLE else None,
            async_processing=True,
        )

        prediction_placeholder = st.empty()
        audio_placeholder = st.empty()

        if webrtc_ctx and webrtc_ctx.video_processor:
            vp = webrtc_ctx.video_processor

            # Keep video processor config in sync with UI
            vp.set_runtime_config(
                model=model,
                class_labels=class_labels,
                use_mediapipe=use_mediapipe,
                improve_lighting_flag=improve_lighting_flag,
                confidence_threshold=confidence_threshold,
                enable_tts=enable_tts,
                interval_ms=interval_ms,
            )

            # Display live prediction info
            with prediction_placeholder.container():
                st.subheader("Live Prediction")

                if not vp.hand_detected:
                    st.write("No clear hand detected yet...")
                elif vp.last_top3 is None:
                    st.write("Analyzing...")
                else:
                    top_label, top_conf = vp.last_top3[0]

                    if top_conf < confidence_threshold:
                        st.markdown("#### Best Guess: **?**")
                        st.write(
                            f"Low confidence ({top_conf*100:.1f}%). The handshape may be unclear."
                        )
                    else:
                        st.markdown(f"#### Best Guess: **{top_label}**")
                        st.write(f"Confidence: {top_conf*100:.1f}%")

                    st.markdown("##### Top 3 (live):")
                    for label, prob in vp.last_top3:
                        st.write(f"- **{label}** — {prob*100:.1f}%")

            # Auto-play TTS audio for new recognized letters
            if enable_tts and vp.tts_audio_path is not None:
                try:
                    with open(vp.tts_audio_path, "rb") as f:
                        audio_bytes = f.read()
                    b64 = base64.b64encode(audio_bytes).decode("utf-8")
                    audio_html = f"""
                        <audio autoplay="true">
                            <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
                        </audio>
                    """
                    audio_placeholder.markdown(audio_html, unsafe_allow_html=True)
                except Exception:
                    pass
                finally:
                    # Reset so we don't replay the same clip on every rerun
                    vp.tts_audio_path = None

    # Instructions
    with st.expander("ℹ️ How to use"):
        st.markdown("""
        ### Upload Image mode
        1. **Upload an image** of an ASL hand sign (letters A–Z).
        2. The model will attempt to detect your hand (if MediaPipe is enabled).
        3. It predicts which letter you're signing and shows the **top 3** candidates.

        ### Webcam mode
        1. Select **Webcam (live)** in the sidebar.
        2. Allow your browser to access the camera.
        3. Show a single ASL letter in front of the camera.
        4. Every few hundred milliseconds, the model re-estimates the letter.
        5. If text-to-speech is enabled and confidence is high, it will **speak the letter automatically**.

        **Tips for best results (both modes):**
        - Use clear, even lighting (no strong backlight).
        - Keep your hand centered and fully visible.
        - Use a plain, non-cluttered background.
        - Make sure the handshape closely matches standard ASL letters.
        """)

    # About section
    with st.expander("📚 About this project"):
        st.markdown("""
        This app recognizes the **American Sign Language (ASL) alphabet (A–Z)** from either single images
        or a live webcam stream.

        **Under the hood:**
        - A convolutional neural network (CNN) trained on thousands of labeled ASL hand images.
        - Optional **MediaPipe hand detection** to crop out background and focus on the hand.
        - Preprocessing to **improve lighting and contrast**, helping in low-light settings.
        - A **confidence-based UI** that warns you when the model is unsure.
        - Optional **text-to-speech** to read out the predicted letter.
        - **Webcam mode** processes video frames every few hundred milliseconds for near-real-time feedback.

        This is a building block towards real-time, continuous sign-to-text translation.
        """)


if __name__ == "__main__":
    print("Starting Streamlit app...")
    main()
