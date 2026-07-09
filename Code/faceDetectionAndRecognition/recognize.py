from pathlib import Path
import argparse
import time

import cv2
import numpy as np
from picamera2 import Picamera2

from utils import detect_faces, extract_embedding, cosine_similarity, draw_face_box


KNOWN_FACES_DIR = Path(__file__).resolve().parent / "known_faces"


def parse_args():
    parser = argparse.ArgumentParser(description="Run live face recognition from camera feed.")
    parser.add_argument("--threshold", type=float, default=0.45, help="Cosine similarity threshold for a match.")
    parser.add_argument("--warmup", type=float, default=1.0, help="Camera warmup time in seconds.")
    parser.add_argument("--delay", type=float, default=0.02, help="Loop delay in seconds.")
    return parser.parse_args()


def load_known_faces():
    db = {}
    KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)
    for npy_file in sorted(KNOWN_FACES_DIR.glob("*.npy")):
        try:
            emb = np.load(npy_file).astype(np.float32).reshape(-1)
            norm = np.linalg.norm(emb)
            if norm == 0:
                continue
            db[npy_file.stem] = emb / norm
        except Exception:
            continue
    return db


def best_match(embedding, known_db):
    best_name = "Unknown"
    best_score = -1.0
    for name, known_emb in known_db.items():
        score = cosine_similarity(embedding, known_emb)
        if score > best_score:
            best_score = score
            best_name = name
    return best_name, best_score


def main():
    args = parse_args()
    known_db = load_known_faces()
    print(f"Loaded {len(known_db)} known face(s).")

    picam = Picamera2()
    config = picam.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)})
    picam.configure(config)
    picam.start()
    time.sleep(args.warmup)

    try:
        while True:
            frame = picam.capture_array()
            faces = detect_faces(frame)

            for face in faces:
                embedding = extract_embedding(frame, face)
                if embedding is None:
                    draw_face_box(frame, face, "Unknown")
                    continue

                name, score = best_match(embedding, known_db)
                if score < args.threshold:
                    name = "Unknown"

                label = f"{name} ({score:.2f})"
                draw_face_box(frame, face, label)

            cv2.putText(
                frame,
                f"Known faces: {len(known_db)} | ESC to quit",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 200, 40),
                2,
            )
            cv2.imshow("Face Recognition", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

            time.sleep(args.delay)
    finally:
        picam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()