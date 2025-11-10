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

@st.cache_resource
def load_model():
    """Load the trained model"""
    try:
        model = tf.keras.models.load_model('asl_model.h5')
        class_labels = np.load('class_labels.npy', allow_pickle=True)
        return model, class_labels
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please train the model first using train_asl_model.py")
        return None, None

def preprocess_image(image):
    """Preprocess the uploaded image for prediction"""
    # Convert PIL Image to numpy array
    img_array = np.array(image)
    
    # Convert to RGB if needed
    if len(img_array.shape) == 2:  # Grayscale
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[2] == 4:  # RGBA
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    
    # Resize to model input size
    img_resized = cv2.resize(img_array, (64, 64))
    
    # Normalize
    img_normalized = img_resized.astype('float32') / 255.0
    
    # Add batch dimension
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    return img_batch

def predict_sign(model, image, class_labels):
    """Make prediction on the uploaded image"""
    # Preprocess
    processed_img = preprocess_image(image)
    
    # Predict
    predictions = model.predict(processed_img, verbose=0)
    
    # Get top 3 predictions
    top_3_idx = np.argsort(predictions[0])[-3:][::-1]
    top_3_probs = predictions[0][top_3_idx]
    top_3_labels = [class_labels[idx] for idx in top_3_idx]
    
    return top_3_labels, top_3_probs

# Main app
def main():
    st.title("🤟 ASL Sign Language Recognition")
    st.write("Upload an image of an ASL hand sign and I'll predict which letter it is!")
    
    # Load model
    model, class_labels = load_model()
    
    if model is None:
        st.stop()
    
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
        
        with col2:
            st.subheader("Prediction")
            
            # Make prediction
            with st.spinner("Analyzing sign..."):
                top_3_labels, top_3_probs = predict_sign(model, image, class_labels)
            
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
    with st.expander("ℹ️ How to use"):
        st.markdown("""
        1. **Upload an image** of an ASL hand sign (letters A-Z)
        2. The model will predict which letter you're signing
        3. You'll see the top 3 most likely predictions with confidence scores
        
        **Tips for best results:**
        - Use clear, well-lit images
        - Keep the hand centered in the frame
        - Use a plain background if possible
        - Make sure the hand sign is clearly visible
        """)
    
    # About section
    with st.expander("📚 About ASL"):
        st.markdown("""
        **American Sign Language (ASL)** is a complete, natural language that uses hand signs, 
        facial expressions, and body language. This app recognizes the ASL alphabet (A-Z).
        
        The model is trained on thousands of ASL hand sign images and uses deep learning 
        to classify which letter is being signed.
        """)

if __name__ == "__main__":
    print("hello")
    main()