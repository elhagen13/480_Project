import os
# CRITICAL: Set these BEFORE importing anything else
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['KMP_INIT_AT_FORK'] = 'FALSE'

import streamlit as st
import tensorflow as tf
# Configure TensorFlow threading
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

import numpy as np
from PIL import Image
import cv2
import mediapipe as mp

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
        font-size: 1.2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize MediaPipe
@st.cache_resource
def init_mediapipe():
    """Initialize MediaPipe Hands"""
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    )
    return hands

@st.cache_resource
def load_model():
    """Load the trained model"""
    try:
        model = tf.keras.models.load_model('asl_mediapipe_model.keras')
        class_labels = np.load('class_labels.npy', allow_pickle=True)
        return model, class_labels
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please train the model first using train_asl_model.py")
        return None, None

def extract_hand_landmarks(image, hands):
    """
    Extract hand landmarks from a PIL Image using MediaPipe.
    Returns a flattened array of 63 values (21 landmarks * 3 coords).
    Returns None if no hand is detected.
    """
    # Convert PIL Image to numpy array
    image_np = np.array(image)
    
    # Convert RGB to BGR for OpenCV (if needed), then back to RGB for MediaPipe
    # PIL images are already in RGB, so we can use directly
    image_rgb = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_BGR2RGB)
    
    # Process the image
    results = hands.process(image_rgb)
    
    if results.multi_hand_landmarks:
        # Get the first hand detected
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Extract x, y, z coordinates for all 21 landmarks
        landmarks = []
        for landmark in hand_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
        
        return np.array(landmarks, dtype='float32')
    
    return None

def predict_sign(model, image, class_labels, hands):
    """Make prediction on the uploaded image using hand landmarks"""
    # Extract landmarks
    landmarks = extract_hand_landmarks(image, hands)
    
    if landmarks is None:
        return None, None, "No hand detected in the image. Please upload an image with a clear hand sign."
    
    # Add batch dimension
    landmarks_batch = np.expand_dims(landmarks, axis=0)
    
    # Predict
    predictions = model.predict(landmarks_batch, verbose=0)
    
    # Get top 3 predictions
    top_3_idx = np.argsort(predictions[0])[-3:][::-1]
    top_3_probs = predictions[0][top_3_idx]
    top_3_labels = [class_labels[idx] for idx in top_3_idx]
    
    return top_3_labels, top_3_probs, None

def draw_landmarks_on_image(image, hands):
    """Draw hand landmarks on the image for visualization"""
    # Convert PIL to numpy
    image_np = np.array(image)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    
    # Process
    results = hands.process(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    
    if results.multi_hand_landmarks:
        mp_drawing = mp.solutions.drawing_utils
        mp_hands = mp.solutions.hands
        
        annotated_image = image_bgr.copy()
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                annotated_image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
            )
        
        # Convert back to RGB for display
        annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(annotated_image)
    
    return image

# Main app
def main():
    st.title("🤟 ASL Sign Language Recognition")
    
    # Load model and MediaPipe
    model, class_labels = load_model()
    if model is None:
        st.stop()
    
    hands = init_mediapipe()
    
    st.info("ℹ️ This model analyzes hand positions using MediaPipe landmarks, not raw images.")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear image of an ASL hand sign"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)
            
            # Show landmarks visualization
            with st.spinner("Detecting hand landmarks..."):
                annotated_image = draw_landmarks_on_image(image, hands)
            
            with st.expander("👁️ View Hand Landmarks"):
                st.image(annotated_image, use_container_width=True)
                st.caption("Green dots show detected hand landmarks")
        
        with col2:
            st.subheader("Prediction")
            
            # Make prediction
            with st.spinner("Analyzing sign..."):
                top_3_labels, top_3_probs, error = predict_sign(model, image, class_labels, hands)
            
            if error:
                st.error(error)
                st.markdown("""
                **Tips for better detection:**
                - Ensure the hand is clearly visible
                - Use good lighting
                - Keep the hand in the center of the image
                - Avoid cluttered backgrounds
                """)
            else:
                # Display results
                st.markdown("### Best Guess:")
                st.markdown(f"# **{top_3_labels[0]}**")
                st.progress(float(top_3_probs[0]))
                st.write(f"Confidence: {top_3_probs[0]*100:.1f}%")
                
                st.markdown("---")
                st.markdown("### Other Possibilities:")
                for i in range(1, 3):
                    col_label, col_prob = st.columns([1, 2])
                    with col_label:
                        st.write(f"**{top_3_labels[i]}**")
                    with col_prob:
                        st.progress(float(top_3_probs[i]))
                        st.caption(f"{top_3_probs[i]*100:.1f}%")
    
    # Instructions
    with st.expander("📖 How to use"):
        st.markdown("""
        1. **Upload an image** of an ASL hand sign
        2. The app will **detect hand landmarks** using MediaPipe
        3. The model will **predict the sign** based on hand position
        4. View the **confidence scores** for top predictions
        
        **Note:** This model uses hand landmark positions (finger joints, palm points) 
        rather than raw image pixels, making it more robust to different backgrounds and lighting.
        """)

if __name__ == "__main__":
    main()