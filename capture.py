import argparse
import os
import re
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
DATASET_DIR = "dataset"
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sanitize_name(name: str) -> str:
    """Keep only safe folder-name characters."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip())
    return cleaned


def _build_duplicate_checker(
    current_person_name: str,
) -> Tuple[Optional[object], Dict[int, str]]:
    """Train a temporary recognizer on existing people to detect duplicate faces."""
    if not hasattr(cv2, "face"):
        return None, {}

    if not os.path.isdir(DATASET_DIR):
        return None, {}

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces = []
    labels = []
    label_to_name: Dict[int, str] = {}

    label_id = 0
    for person_name in sorted(os.listdir(DATASET_DIR)):
        person_dir = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue
        if person_name == current_person_name:
            continue

        person_images = 0
        for filename in sorted(os.listdir(person_dir)):
            file_path = os.path.join(person_dir, filename)
            if not os.path.isfile(file_path):
                continue

            _, extension = os.path.splitext(filename)
            if extension.lower() not in VALID_IMAGE_EXTENSIONS:
                continue

            image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue

            image = cv2.resize(image, (200, 200))
            faces.append(image)
            labels.append(label_id)
            person_images += 1

        if person_images > 0:
            label_to_name[label_id] = person_name
            label_id += 1

    if not faces:
        return None, {}

    recognizer.train(faces, np.array(labels))
    return recognizer, label_to_name


def _person_has_saved_samples(person_name: str) -> bool:
    """Return True if dataset/person_name already contains valid image samples."""
    person_dir = os.path.join(DATASET_DIR, person_name)
    if not os.path.isdir(person_dir):
        return False

    for filename in os.listdir(person_dir):
        file_path = os.path.join(person_dir, filename)
        if not os.path.isfile(file_path):
            continue
        _, extension = os.path.splitext(filename)
        if extension.lower() in VALID_IMAGE_EXTENSIONS:
            return True

    return False


def collect_dataset(
    person_name: str,
    target_samples: int = 30,
    duplicate_threshold: float = 55.0,
) -> None:
    """Capture face images from webcam and save them in dataset/person_name/."""
    person_name = sanitize_name(person_name)
    if not person_name:
        raise ValueError("Person name cannot be empty after sanitization.")

    if _person_has_saved_samples(person_name):
        raise FileExistsError(
            f"Duplicate name detected: '{person_name}' already exists in dataset. "
            "Use a different name or remove old samples first."
        )

    if not os.path.exists(CASCADE_PATH):
        raise FileNotFoundError(f"Haar Cascade not found at: {CASCADE_PATH}")

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar Cascade classifier.")

    save_dir = os.path.join("dataset", person_name)
    os.makedirs(save_dir, exist_ok=True)

    duplicate_checker, duplicate_labels = _build_duplicate_checker(person_name)

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions and availability.")

    print("\nStarting capture...")
    print(f"Person: {person_name}")
    print(f"Target images: {target_samples}")
    if duplicate_checker is not None:
        print(f"Duplicate check: ON (threshold {duplicate_threshold:.1f})")
    else:
        print("Duplicate check: OFF (no existing dataset or cv2.face unavailable)")
    print("Press 'q' to stop early.\n")

    image_count = 0
    duplicate_found = False

    try:
        while image_count < target_samples:
            ret, frame = camera.read()
            if not ret:
                print("Warning: Could not read frame from webcam.")
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))

            for (x, y, w, h) in faces:
                # Crop, normalize size, and store grayscale face image.
                face_roi = gray[y:y + h, x:x + w]
                face_resized = cv2.resize(face_roi, (200, 200))

                # Stop duplicates by checking similarity against existing people.
                if duplicate_checker is not None:
                    predicted_id, confidence = duplicate_checker.predict(face_resized)
                    matched_name = duplicate_labels.get(predicted_id)
                    if matched_name and confidence < duplicate_threshold:
                        duplicate_found = True
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                        cv2.putText(
                            frame,
                            f"Duplicate of {matched_name} ({confidence:.1f})",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2,
                        )
                        print(
                            "Duplicate face detected. "
                            f"Likely match: {matched_name} (confidence {confidence:.1f})"
                        )
                        break

                image_count += 1
                image_path = os.path.join(save_dir, f"image{image_count}.jpg")
                cv2.imwrite(image_path, face_resized)

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"Captured: {image_count}/{target_samples}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                # Save one face per frame for more varied samples.
                break

            cv2.imshow("Dataset Collection", frame)

            if duplicate_found:
                print("Capture exited automatically due to duplicate face.")
                break

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("Capture stopped by user.")
                break

        print(f"Capture complete. Saved {image_count} images in {save_dir}")

    finally:
        camera.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture face dataset for one person.")
    parser.add_argument("--name", required=True, help="Person name for dataset folder.")
    parser.add_argument("--samples", type=int, default=30, help="Number of face images to capture.")
    parser.add_argument(
        "--duplicate-threshold",
        type=float,
        default=55.0,
        help="Duplicate-face threshold (lower is stricter for LBPH).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        collect_dataset(args.name, args.samples, args.duplicate_threshold)
    except Exception as exc:
        print(f"Error: {exc}")
