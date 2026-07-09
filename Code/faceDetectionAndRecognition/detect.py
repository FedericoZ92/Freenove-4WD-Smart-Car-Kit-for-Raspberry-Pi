import argparse
import time

import cv2
from picamera2 import Picamera2

from utils import detect_faces, draw_face_box


def parse_args():
    parser = argparse.ArgumentParser(description="Live face detection only (no recognition).")
    parser.add_argument("--warmup", type=float, default=1.0, help="Camera warmup time in seconds.")
    parser.add_argument("--delay", type=float, default=0.02, help="Loop delay in seconds.")
    return parser.parse_args()


def main():
    args = parse_args()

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
                score = float(face[-1]) if len(face) > 0 else 0.0
                draw_face_box(frame, face, f"Face {score:.2f}")

            cv2.putText(
                frame,
                f"Faces: {len(faces)} | ESC to quit",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 200, 40),
                2,
            )
            cv2.imshow("Face Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

            time.sleep(args.delay)
    finally:
        picam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
