import os
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"

DETECTOR_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"


def _validate_model_path(model_path: Path) -> str:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return os.fspath(model_path)


def create_detector(score_threshold: float = 0.9, nms_threshold: float = 0.3, top_k: int = 5000):
    model_path = _validate_model_path(DETECTOR_MODEL_PATH)
    return cv2.FaceDetectorYN.create(model_path, "", (320, 320), score_threshold, nms_threshold, top_k)


def create_recognizer():
    model_path = _validate_model_path(RECOGNIZER_MODEL_PATH)
    return cv2.FaceRecognizerSF.create(model_path, "")


detector = create_detector()
recognizer = create_recognizer()


def detect_faces(frame: np.ndarray) -> List[np.ndarray]:
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)
    if faces is None:
        return []
    return sorted(list(faces), key=lambda row: row[-1], reverse=True)


def extract_embedding(frame: np.ndarray, face: np.ndarray) -> Optional[np.ndarray]:
    if face is None:
        return None
    try:
        aligned_face = recognizer.alignCrop(frame, face)
        embedding = recognizer.feature(aligned_face)
    except cv2.error:
        return None

    if embedding is None:
        return None

    embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return None
    return embedding / norm


def cosine_similarity(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
    a = np.asarray(embedding_a, dtype=np.float32).reshape(-1)
    b = np.asarray(embedding_b, dtype=np.float32).reshape(-1)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def draw_face_box(frame: np.ndarray, face: np.ndarray, label: Optional[str] = None) -> None:
    x, y, w, h = [int(v) for v in face[:4]]
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 220, 0), 2)
    if label:
        cv2.putText(frame, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)