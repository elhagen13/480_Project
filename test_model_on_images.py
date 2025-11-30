import os
import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = 64  # same as training

# Load model + labels
model = tf.keras.models.load_model("asl_model.h5")
class_labels = np.load("class_labels.npy")

DATA_DIR = "./asl_alphabet_train"

# pick a couple of classes to test
test_classes = ["A", "B", "C"]

for cls in test_classes:
    class_dir = os.path.join(DATA_DIR, cls)
    img_names = os.listdir(class_dir)[:10]  # test first 10
    correct = 0
    total = 0

    for img_name in img_names:
        img_path = os.path.join(class_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        # same preprocessing as training!
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype("float32") / 255.0
        img_batch = np.expand_dims(img, axis=0)

        preds = model.predict(img_batch, verbose=0)[0]
        pred_idx = np.argmax(preds)
        pred_label = class_labels[pred_idx]

        total += 1
        if pred_label == cls:
            correct += 1

    print(f"Class {cls}: {correct}/{total} correct")
