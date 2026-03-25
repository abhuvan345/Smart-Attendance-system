import csv
import json
import os
from datetime import datetime

import cv2


MODEL_PATH = "trainer.yml"
LABELS_PATH = "labels.json"
ATTENDANCE_PATH = "attendance.csv"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def ensure_attendance_file(path: str) -> None:
    """Create attendance file with header if it does not exist."""
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["Name", "Time", "Date"])


def mark_attendance(name: str, already_marked: set) -> bool:
    """Mark attendance once per session per person."""
    if name in already_marked:
        return False

    now = datetime.now()
    time_str = now.strftime("%H:%M:%S")
    date_str = now.strftime("%Y-%m-%d")

    with open(ATTENDANCE_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([name, time_str, date_str])

    already_marked.add(name)
    return True


def recognize_and_mark_attendance(confidence_threshold: float = 70.0) -> None:
    """Run live face recognition and mark attendance to CSV."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model file trainer.yml not found. Run training first.")

    if not os.path.exists(LABELS_PATH):
        raise FileNotFoundError("labels.json not found. Run training first.")

    if not os.path.exists(CASCADE_PATH):
        raise FileNotFoundError(f"Haar Cascade not found at: {CASCADE_PATH}")

    ensure_attendance_file(ATTENDANCE_PATH)

    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        id_to_name = json.load(file)

    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV face module not found. Install opencv-contrib-python in your environment."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar Cascade classifier.")

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions and availability.")

    print("Starting recognition...")
    print("Press 'q' to quit.\n")

    session_marked = set()

    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                print("Warning: Could not read frame from webcam.")
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))

            for (x, y, w, h) in faces:
                face_roi = gray[y:y + h, x:x + w]
                face_resized = cv2.resize(face_roi, (200, 200))

                predicted_id, confidence = recognizer.predict(face_resized)

                if confidence < confidence_threshold:
                    name = id_to_name.get(str(predicted_id), "Unknown")
                    is_new = mark_attendance(name, session_marked)
                    status = "Marked" if is_new else "Already Marked"
                    label = f"{name} ({confidence:.1f})"
                    color = (0, 255, 0)
                else:
                    status = "Unknown"
                    label = f"Unknown ({confidence:.1f})"
                    color = (0, 0, 255)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(frame, status, (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

            cv2.imshow("Smart Attendance", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        recognize_and_mark_attendance()
    except Exception as exc:
        print(f"Error: {exc}")
