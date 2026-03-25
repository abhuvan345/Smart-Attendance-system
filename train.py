import json
import os

import cv2
import numpy as np


DATASET_DIR = "dataset"
MODEL_PATH = "trainer.yml"
LABELS_PATH = "labels.json"


def train_model() -> None:
    """Train LBPH recognizer from all images in dataset directory."""
    if not os.path.isdir(DATASET_DIR):
        raise FileNotFoundError("Dataset directory not found. Please collect data first.")

    people = sorted(
        [name for name in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, name))]
    )

    if not people:
        raise RuntimeError("No person folders found in dataset. Add data before training.")

    faces = []
    labels = []
    id_to_name = {}

    for label_id, person_name in enumerate(people):
        id_to_name[label_id] = person_name
        person_dir = os.path.join(DATASET_DIR, person_name)

        for filename in os.listdir(person_dir):
            file_path = os.path.join(person_dir, filename)
            if not os.path.isfile(file_path):
                continue

            image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                print(f"Skipping unreadable file: {file_path}")
                continue

            image = cv2.resize(image, (200, 200))
            faces.append(image)
            labels.append(label_id)

    if not faces:
        raise RuntimeError("No valid images found for training.")

    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV face module not found. Install opencv-contrib-python in your environment."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_PATH)

    with open(LABELS_PATH, "w", encoding="utf-8") as file:
        json.dump(id_to_name, file, indent=2)

    print("Training finished successfully.")
    print(f"Model saved: {MODEL_PATH}")
    print(f"Labels saved: {LABELS_PATH}")
    print(f"People trained: {len(people)} | Images used: {len(faces)}")


if __name__ == "__main__":
    try:
        train_model()
    except Exception as exc:
        print(f"Error: {exc}")
