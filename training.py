import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os
from sklearn.model_selection import train_test_split
import cv2
import kagglehub
import mediapipe as mp

# Configuration
BATCH_SIZE = 32
EPOCHS = 50
NUM_LANDMARKS = 21  # MediaPipe hand landmarks
NUM_COORDS = 3  # x, y, z for each landmark
INPUT_SIZE = NUM_LANDMARKS * NUM_COORDS  # 63 features

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)


def discover_classes(data_dirs):
    """
    Discover a consistent, sorted list of classes
    across all data_dirs. Assumes folder names represent classes.
    """
    all_class_sets = []
    for data_dir in data_dirs:
        classes = sorted([
            d for d in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, d))
        ])
        all_class_sets.append(set(classes))

    # Union of all class names across datasets
    union_classes = sorted(set().union(*all_class_sets))
    print(f"Discovered {len(union_classes)} classes across datasets: {union_classes}")

    class_to_idx = {cls_name: i for i, cls_name in enumerate(union_classes)}
    return union_classes, class_to_idx


def extract_hand_landmarks(image):
    """
    Extract hand landmarks from an image using MediaPipe.
    Returns a flattened array of 63 values (21 landmarks * 3 coords).
    Returns None if no hand is detected.
    """
    # Convert BGR to RGB (MediaPipe expects RGB)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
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


def load_asl_data_from_dirs(data_dirs):
    """
    Load ASL images from multiple root directories,
    extract hand landmarks, and concatenate them.

    Expected structure for each data_dir:
        data_dir/
            A/
                img1.jpg
                ...
            B/
            ...
    Only folders matching known class names are used.
    """
    landmarks_list = []
    labels = []

    # Get a unified class list and mapping
    classes, class_to_idx = discover_classes(data_dirs)

    total_images = 0
    successful_extractions = 0

    for data_dir in data_dirs:
        print(f"\nLoading from dataset root: {data_dir}")
        for class_name in classes:
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.isdir(class_dir):
                # This dataset might not contain this class; skip
                continue

            label_idx = class_to_idx[class_name]
            print(f"  Processing class {class_name} (label {label_idx})...", end=" ")

            class_count = 0
            for img_name in os.listdir(class_dir):
                img_path = os.path.join(class_dir, img_name)
                total_images += 1

                img = cv2.imread(img_path)
                if img is None:
                    continue

                # Extract hand landmarks
                landmarks = extract_hand_landmarks(img)
                
                if landmarks is not None:
                    landmarks_list.append(landmarks)
                    labels.append(label_idx)
                    successful_extractions += 1
                    class_count += 1

            print(f"extracted {class_count} samples")

    landmarks_array = np.array(landmarks_list, dtype="float32")
    labels = np.array(labels, dtype="int32")

    print("\n" + "="*50)
    print(f"Total images processed: {total_images}")
    print(f"Successful landmark extractions: {successful_extractions}")
    print(f"Success rate: {successful_extractions/total_images*100:.2f}%")
    print("="*50)
    print("\nLandmarks shape:", landmarks_array.shape)
    print("Labels shape:", labels.shape)
    print("Unique labels:", np.unique(labels))
    print("Label range: min =", labels.min(), "max =", labels.max())

    return landmarks_array, labels, classes


def create_model(num_classes):
    """Create a neural network for hand landmark classification."""
    model = keras.Sequential([
        layers.Input(shape=(INPUT_SIZE,)),
        
        # First dense block
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Second dense block
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Third dense block
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def train_model(data_dirs, model_save_path='asl_mediapipe_model.keras'):
    """Train the ASL recognition model on hand landmarks from one or more datasets."""

    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]

    # Load & extract landmarks
    print("Loading dataset(s) and extracting hand landmarks...")
    X, y, classes = load_asl_data_from_dirs(data_dirs)

    # Sanity checks
    assert y.min() == 0, "Labels should start at 0"
    assert y.max() == len(classes) - 1, "Max label should be num_classes - 1"
    assert X.shape[1] == INPUT_SIZE, f"Expected {INPUT_SIZE} features, got {X.shape[1]}"

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print("X_train min/max/mean:", X_train.min(), X_train.max(), X_train.mean())

    num_classes = len(classes)
    print("Number of classes:", num_classes)

    # Create model
    model = create_model(num_classes)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            patience=10, 
            restore_best_weights=True,
            monitor='val_accuracy'
        ),
        keras.callbacks.ReduceLROnPlateau(
            factor=0.5, 
            patience=5,
            monitor='val_loss',
            min_lr=1e-7
        )
    ]

    print("\nTraining model...")
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        shuffle=True,
        verbose=1
    )

    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}")

    # Save model in new Keras format
    model.save(model_save_path)
    print(f"Model saved to {model_save_path}")

    # Save class labels
    np.save('class_labels.npy', np.array(classes))
    print("Class labels saved to class_labels.npy")

    return model, history


if __name__ == "__main__":
    # Kaggle dataset
    kaggle_path = kagglehub.dataset_download("grassknoted/asl-alphabet")
    DATA_DIR_1 = f"{kaggle_path}/asl_alphabet_train/asl_alphabet_train"

    kaggle_path2 = kagglehub.dataset_download("lexset/synthetic-asl-alphabet")
    DATA_DIR_2 = f"{kaggle_path2}/Train_Alphabet"

    model, history = train_model([DATA_DIR_1, DATA_DIR_2])

    print("\nTraining complete! You can now run the Streamlit app.")
    
    # Close MediaPipe hands
    hands.close()