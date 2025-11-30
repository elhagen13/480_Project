import numpy as np
import tensorflow as tf
import cv2

IMG_SIZE = 64

# Load model + labels
model = tf.keras.models.load_model("asl_model.h5")
class_labels = np.load("class_labels.npy", allow_pickle=True)

# Path to your screenshot
IMG_PATH = "Screenshot 2025-11-29 171954.png"

img = cv2.imread(IMG_PATH)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
img = img.astype("float32") / 255.0
batch = np.expand_dims(img, axis=0)

preds = model.predict(batch, verbose=0)[0]
idx = np.argmax(preds)
label = class_labels[idx]
conf = float(preds[idx])

print("Predicted:", label, "confidence:", conf)
print("Top-5:")
top5 = np.argsort(preds)[-5:][::-1]
for i in top5:
    print(class_labels[i], float(preds[i]))
