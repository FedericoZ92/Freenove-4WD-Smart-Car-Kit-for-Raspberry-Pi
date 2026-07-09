from pathlib import Path
import argparse
import time

import cv2
import numpy as np
from picamera2 import Picamera2

from utils import detect_faces, extract_embedding, draw_face_box


KNOWN_FACES_DIR = Path(__file__).resolve().parent / "known_faces"


def parse_args():
	parser = argparse.ArgumentParser(description="Enroll a face into the local database.")
	parser.add_argument("name", help="Person name to save (used as file name).")
	parser.add_argument("--samples", type=int, default=10, help="Number of face samples to collect.")
	parser.add_argument("--warmup", type=float, default=1.0, help="Camera warmup time in seconds.")
	parser.add_argument("--delay", type=float, default=0.08, help="Loop delay in seconds.")
	return parser.parse_args()


def main():
	args = parse_args()
	KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)

	picam = Picamera2()
	config = picam.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)})
	picam.configure(config)
	picam.start()
	time.sleep(args.warmup)

	embeddings = []
	print("Enrollment started. Keep one face centered. Press ESC to cancel.")

	try:
		while len(embeddings) < args.samples:
			frame = picam.capture_array()
			faces = detect_faces(frame)

			if faces:
				best_face = faces[0]
				embedding = extract_embedding(frame, best_face)
				draw_face_box(frame, best_face, f"{args.name}: {len(embeddings) + 1}/{args.samples}")
				if embedding is not None:
					embeddings.append(embedding)

			cv2.putText(
				frame,
				f"Collected {len(embeddings)}/{args.samples}",
				(10, 28),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.75,
				(40, 200, 255),
				2,
			)
			cv2.imshow("Enroll Face", frame)

			key = cv2.waitKey(1) & 0xFF
			if key == 27:
				print("Enrollment cancelled.")
				return

			time.sleep(args.delay)

		mean_embedding = np.mean(np.vstack(embeddings), axis=0)
		norm = np.linalg.norm(mean_embedding)
		if norm != 0:
			mean_embedding = mean_embedding / norm

		output_path = KNOWN_FACES_DIR / f"{args.name}.npy"
		np.save(output_path, mean_embedding.astype(np.float32))
		print(f"Saved embedding to: {output_path}")
	finally:
		picam.stop()
		cv2.destroyAllWindows()


if __name__ == "__main__":
	main()