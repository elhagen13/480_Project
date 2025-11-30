import os
import cv2
import numpy as np

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    mp = None

IMG_SIZE = 64

# Input dataset (original Kaggle-like)
INPUT_DIR = "./asl_alphabet_train"
# Output dataset (pre-cropped)
OUTPUT_DIR = "./asl_alphabet_train_mp"


def detect_hand_region(img_rgb, min_detection_confidence=0.5):
    """Return cropped RGB image around the hand, or None if no hand."""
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

        x_min = int(max(min(xs) * w - 20, 0))
        x_max = int(min(max(xs) * w + 20, w))
        y_min = int(max(min(ys) * h - 20, 0))
        y_max = int(min(max(ys) * h + 20, h))

        if x_max <= x_min or y_max <= y_min:
            return None

        return img_rgb[y_min:y_max, x_min:x_max]


def main():
    if not MEDIAPIPE_AVAILABLE:
        print("ERROR: mediapipe not installed. Run `pip install mediapipe` in your venv.")
        return

    if not os.path.isdir(INPUT_DIR):
        print(f"ERROR: Input dataset folder not found: {INPUT_DIR}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    classes = sorted(
        [d for d in os.listdir(INPUT_DIR) if os.path.isdir(os.path.join(INPUT_DIR, d))]
    )
    print(f"Found {len(classes)} classes: {classes}")

    total = 0
    saved = 0

    for class_name in classes:
        in_class_dir = os.path.join(INPUT_DIR, class_name)
        out_class_dir = os.path.join(OUTPUT_DIR, class_name)
        os.makedirs(out_class_dir, exist_ok=True)

        img_names = os.listdir(in_class_dir)
        print(f"\nProcessing class '{class_name}' with {len(img_names)} images...")

        for i, img_name in enumerate(img_names, start=1):
            img_path = os.path.join(in_class_dir, img_name)
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                continue

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            cropped = detect_hand_region(img_rgb)

            if cropped is None:
                # fallback – use full image if hand not detected
                cropped = img_rgb

            cropped = cv2.resize(cropped, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

            # save as PNG to output dir
            out_path = os.path.join(out_class_dir, f"{os.path.splitext(img_name)[0]}.png")
            cv2.imwrite(out_path, cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))

            total += 1
            saved += 1

            if i % 500 == 0:
                print(f"  Processed {i} images in class '{class_name}'...")

    print(f"\nDone. Saved {saved} preprocessed images to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
