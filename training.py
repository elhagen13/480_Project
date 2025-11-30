import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split

# use mediapipe
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True

    mp_hands = mp.solutions.hands
    hands_detector = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5,
    )
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    mp = None
    mp_hands = None
    hands_detector = None

# Landmark config
NUM_LANDMARKS = 21
NUM_COORDS = 3
INPUT_SIZE = NUM_LANDMARKS * NUM_COORDS

# training parameters
BATCH_SIZE = 32
EPOCHS = 50
MAX_IMAGES_PER_CLASS = 400


def extract_hand_landmarks_from_bgr(img_bgr):
    if not MEDIAPIPE_AVAILABLE or hands_detector is None:
        return None

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(img_rgb)

    if not results.multi_hand_landmarks:
        return None

    hand_landmarks = results.multi_hand_landmarks[0]
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.extend([lm.x, lm.y, lm.z])

    return np.array(landmarks, dtype="float32")

# load data from datasets
def load_asl_data(data_dir: str):
    if not MEDIAPIPE_AVAILABLE:
        raise RuntimeError(
            "MediaPipe is required for this training script. "
            "Install it with `pip install mediapipe`."
        )

    landmarks_list = []
    labels = []

    classes = sorted(
        [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    )
    print(f"Found {len(classes)} classes: {classes}")

    total_images = 0
    successful = 0

    for label_idx, class_name in enumerate(classes):
        class_dir = os.path.join(data_dir, class_name)
        print(f"Loading class '{class_name}'...")

        img_names = os.listdir(class_dir)
        np.random.shuffle(img_names)
        img_names = img_names[:MAX_IMAGES_PER_CLASS]

        class_count = 0
        for img_name in img_names:
            img_path = os.path.join(class_dir, img_name)
            total_images += 1

            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                continue

            landmarks = extract_hand_landmarks_from_bgr(img_bgr)
            if landmarks is None:
                continue

            landmarks_list.append(landmarks)
            labels.append(label_idx)
            class_count += 1
            successful += 1

        print(f"  extracted {class_count} samples")

    X = np.array(landmarks_list, dtype="float32")
    y = np.array(labels, dtype="int32")

    print("\n" + "=" * 50)
    print(f"Total images processed: {total_images}")
    print(f"Successful landmark extractions: {successful}")
    if total_images > 0:
        print(f"Success rate: {successful / total_images * 100:.2f}%")
    print("=" * 50)
    print("Landmarks shape:", X.shape)
    print("Labels shape:", y.shape)
    print("Unique labels:", np.unique(y))

    return X, y, classes


def create_model(num_classes: int):
    """ Dense network for asl classification """

    model = keras.Sequential(
        [
            layers.Input(shape=(INPUT_SIZE,)),

            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),

            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),

            layers.Dense(64, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.2),

            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    return model


def train_model(data_dir, model_save_path="asl_mediapipe_model.keras"):
    """Train the ASL recognition model on hand landmarks."""

    print("Loading dataset and extracting landmarks...")
    X, y, classes = load_asl_data(data_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print("X_train min/max/mean:", X_train.min(), X_train.max(), X_train.mean())
    print("Number of classes:", len(classes))

    model = create_model(len(classes))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            patience=10,
            restore_best_weights=True,
            monitor="val_accuracy",
        ),
        keras.callbacks.ReduceLROnPlateau(
            factor=0.5,
            patience=5,
            monitor="val_loss",
            min_lr=1e-7,
        ),
    ]

    print("\nTraining model...")
    history = model.fit(
        X_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}")

    model.save(model_save_path)
    print(f"Model saved to {model_save_path}")

    np.save("class_labels.npy", np.array(classes))
    print("Class labels saved to class_labels.npy")

    return model, history


if __name__ == "__main__":
    print("Starting training script...")
    DATA_DIR = "./asl_alphabet_train"
    print("Path to dataset files:", DATA_DIR)

    if not os.path.isdir(DATA_DIR):
        print(
            f"ERROR: Dataset directory '{DATA_DIR}' not found. "
            "Please download/unzip your ASL dataset into this path or update DATA_DIR."
        )
    else:
        if not MEDIAPIPE_AVAILABLE:
            print(
                "ERROR: mediapipe is not installed. "
                "Install it with `pip install mediapipe` and run again."
            )
        else:
            model, history = train_model(DATA_DIR)
            print("\nTraining complete! You can now run the Streamlit app.")
            hands_detector.close()
