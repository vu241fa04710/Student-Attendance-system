"""
face_engine.py
----------------
Shared OpenCV logic used by both the web app (dashboard/app.py) and the
standalone CLI scripts (dataset_creator.py, train_model.py,
recognize_attendance.py). Keeping this in one place means the detection /
recognition / training code only has to be written once.
"""

import os
import cv2
import numpy as np
from PIL import Image

FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
DATASET_DIR = "dataset"
TRAINER_PATH = "trainer/trainer.yml"

# LBPH returns a "distance" — LOWER means a more confident match.
# LBPH distance 50 corresponds to the displayed 50% confidence.
CONFIDENCE_THRESHOLD = 50
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
DETECTION_WIDTH = 640


def get_face_detector():
    detector = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    if detector.empty():
        raise RuntimeError(
            f"Face detector data not found: {FACE_CASCADE_PATH}. "
            "Reinstall opencv-contrib-python==4.11.0.86."
        )
    return detector


def open_camera():
    """Open a low-latency webcam stream with a stable resolution.

    Tries several common camera indexes and falls back gracefully when no
    webcam is attached or when the system does not expose a usable camera.
    """
    camera = None
    candidates = []

    if os.name == "nt":
        candidates.extend([
            (0, cv2.CAP_DSHOW),
            (1, cv2.CAP_DSHOW),
            (0, cv2.CAP_ANY),
            (1, cv2.CAP_ANY),
        ])
    candidates.extend([
        (0, cv2.CAP_ANY),
        (1, cv2.CAP_ANY),
        (2, cv2.CAP_ANY),
    ])

    seen = set()
    for index, backend in candidates:
        key = (index, backend)
        if key in seen:
            continue
        seen.add(key)

        try:
            camera = cv2.VideoCapture(index, backend)
            if camera.isOpened():
                break
        except Exception:
            camera = None
        finally:
            if camera is not None and not camera.isOpened():
                camera.release()
                camera = None

    if camera is None:
        return None

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


def load_recognizer():
    """Load the trained LBPH model. Returns None if it hasn't been trained yet."""
    if not os.path.exists(TRAINER_PATH):
        return None
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_PATH)
    return recognizer


def detect_and_recognize(frame, detector, recognizer, names_map):
    """
    Detect every face in a frame, try to recognize each one, and draw
    boxes/labels directly onto the frame.

    Returns (annotated_frame, results) where results is a list of dicts:
        {"student_id": int|None, "name": str, "confidence": float}
    student_id is None when the face isn't recognized (Unknown).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    detection_gray = gray
    scale = 1.0
    if gray.shape[1] > DETECTION_WIDTH:
        scale = DETECTION_WIDTH / gray.shape[1]
        detection_gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    faces = detector.detectMultiScale(
        detection_gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )
    results = []

    for (x, y, w, h) in faces:
        if scale != 1.0:
            x, y, w, h = [round(value / scale) for value in (x, y, w, h)]
        student_id, name, confidence = None, "Unknown", 999

        if recognizer is not None:
            predicted_id, confidence = recognizer.predict(gray[y:y + h, x:x + w])
            if confidence <= CONFIDENCE_THRESHOLD:
                student_id = predicted_id
                name = names_map.get(predicted_id, "Unknown")

        color = (0, 200, 90) if student_id is not None and name != "Unknown" else (60, 60, 220)
        label = f"{name} ({round(100 - confidence)}%)" if student_id is not None else "Unknown"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.rectangle(frame, (x, y - 26), (x + w, y), color, -1)
        cv2.putText(frame, label, (x + 4, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        results.append({"student_id": student_id, "name": name, "confidence": confidence})

    return frame, results


def save_face_sample(frame, gray, box, register_number, name, sample_index):
    """Crop a detected face and save it into the dataset folder for training."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    x, y, w, h = box
    face_img = gray[y:y + h, x:x + w]
    safe_name = "".join(c for c in name if c.isalnum() or c in (" ", "_")).strip().replace(" ", "_")
    filename = f"{DATASET_DIR}/{safe_name}.{register_number}.{sample_index}.jpg"
    cv2.imwrite(filename, face_img)
    return filename


def get_images_and_labels(dataset_dir=DATASET_DIR):
    image_paths = [
        os.path.join(dataset_dir, f) for f in os.listdir(dataset_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    face_samples, ids = [], []

    for image_path in image_paths:
        filename = os.path.basename(image_path)
        try:
            student_id = int(filename.split(".")[1])
        except (IndexError, ValueError):
            continue

        pil_img = Image.open(image_path).convert("L")
        img_np = np.array(pil_img, "uint8")
        face_samples.append(img_np)
        ids.append(student_id)

    return face_samples, ids


def train_model_from_dataset():
    """
    Train (or re-train) the LBPH recognizer on everything currently in the
    dataset folder. Returns (success: bool, message: str).
    """
    if not os.path.exists(DATASET_DIR) or len(os.listdir(DATASET_DIR)) == 0:
        return False, "No face images found in the dataset folder yet."

    os.makedirs("trainer", exist_ok=True)
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    faces, ids = get_images_and_labels(DATASET_DIR)
    if len(faces) == 0:
        return False, "No valid training images were found."

    recognizer.train(faces, np.array(ids))
    recognizer.write(TRAINER_PATH)

    unique_count = len(set(ids))
    return True, f"Model trained successfully on {unique_count} student(s) / {len(faces)} image(s)."
