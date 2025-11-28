import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import kagglehub  # still available if you want to auto-download datasets

# Configuration
IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 20
NUM_CLASSES = 26  # A-Z (assumes your dataset folders correspond to these letters)


def load_asl_data(data_dir):
    """
    Load ASL dataset from directory structure:

    data_dir/
        A/
            img1.jpg
            img2.jpg
        B/
            img1.jpg
        ...
    """
    images = []
    labels = []

    # Get all class folders (e.g., A-Z)
    classes = sorted(
        [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    )

    print(f"Found {len(classes)} classes: {classes}")

    for label_idx, class_name in enumerate(classes):
        class_dir = os.path.join(data_dir, class_name)
        print(f"Loading class '{class_name}'...")

        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)

            # Read and preprocess image
            img = cv2.imread(img_path)
            if img is None:
                continue

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            images.append(img)
            labels.append(label_idx)

    images = np.array(images, dtype="float32")
    labels = np.array(labels, dtype="int32")

    return images, labels, classes


def create_model(num_classes: int):
    """Create a CNN model for ASL recognition with built-in data augmentation."""

    # Data augmentation is applied only during training
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.2),
        ],
        name="data_augmentation",
    )

    model = keras.Sequential(
        [
            layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
            data_augmentation,  # makes training more robust to real-world conditions

            # First convolutional block
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),

            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),

            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),

            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    return model


def train_model(data_dir, model_save_path="asl_model.h5"):
    """Train the ASL recognition model."""

    # Load data
    print("Loading dataset...")
    X, y, classes = load_asl_data(data_dir)

    # Normalize pixel values to [0, 1]
    X = X / 255.0

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # Create model
    model = create_model(len(classes))

    # Compile model
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            patience=5, restore_best_weights=True, monitor="val_loss"
        ),
        keras.callbacks.ReduceLROnPlateau(
            factor=0.5, patience=3, verbose=1, monitor="val_loss"
        ),
    ]

    # Train model
    print("\nTraining model...")
    history = model.fit(
        X_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}")

    # Save model
    model.save(model_save_path)
    print(f"Model saved to {model_save_path}")

    # Save class labels (e.g., ['A', 'B', ...])
    np.save("class_labels.npy", classes)
    print("Class labels saved to class_labels.npy")

    return model, history


if __name__ == "__main__":
    # Update this path to your ASL dataset directory
    print("Starting training script...")

    # Example: local folder with per-letter subdirectories
    DATA_DIR = "./asl_alphabet_train"
    print("Path to dataset files:", DATA_DIR)

    if not os.path.isdir(DATA_DIR):
        print(
            f"ERROR: Dataset directory '{DATA_DIR}' not found. "
            "Please download/unzip your ASL dataset into this path or update DATA_DIR."
        )
    else:
        model, history = train_model(DATA_DIR)
        print("\nTraining complete! You can now run the Streamlit app (run_webapp.sh).")
