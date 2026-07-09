from picamera2 import Picamera2
import cv2
import time

picam = Picamera2()
config = picam.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)})
picam.configure(config)
picam.start()
time.sleep(0.5)

try:
    while True:
        frame = picam.capture_array()

        cv2.imshow("Camera", frame)

        if (cv2.waitKey(1) & 0xFF) == 27:
            break
finally:
    picam.stop()
    cv2.destroyAllWindows()