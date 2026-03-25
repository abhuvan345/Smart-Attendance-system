import argparse
import os
import re

import cv2


CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def sanitize_name(name: str) -> str:
    """Keep only safe folder-name characters."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip())
    return cleaned


def collect_dataset(person_name: str, target_samples: int = 30) -> None:
    """Capture face images from webcam and save them in dataset/person_name/."""
    person_name = sanitize_name(person_name)
    if not person_name:
        raise ValueError("Person name cannot be empty after sanitization.")

    if not os.path.exists(CASCADE_PATH):
        raise FileNotFoundError(f"Haar Cascade not found at: {CASCADE_PATH}")

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar Cascade classifier.")

    save_dir = os.path.join("dataset", person_name)
    os.makedirs(save_dir, exist_ok=True)

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions and availability.")

    print("\nStarting capture...")
    print(f"Person: {person_name}")
    print(f"Target images: {target_samples}")
    print("Press 'q' to stop early.\n")

    image_count = 0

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
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        collect_dataset(args.name, args.samples)
    except Exception as exc:
        print(f"Error: {exc}")
