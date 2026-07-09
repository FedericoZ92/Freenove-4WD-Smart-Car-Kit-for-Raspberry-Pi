# Face Detection and Recognition

This folder contains a minimal face enrollment and live recognition workflow for Raspberry Pi using:
- YuNet face detection (OpenCV DNN)
- SFace face recognition embeddings (OpenCV DNN)
- Picamera2 camera capture

## Folder Contents

- `test-camera.py`: quick camera preview test
- `enroll.py`: capture one person's face embedding and save it
- `recognize.py`: live recognition from camera feed
- `utils.py`: model loading and helper functions
- `known_faces/`: saved face embeddings (`.npy` files)

## Model Files

The scripts expect these model files in the project-level `models/` folder:

- `models/face_detection_yunet_2023mar.onnx`
- `models/face_recognition_sface_2021dec.onnx`

If either model is missing, `utils.py` raises a clear file-not-found error.

## Prerequisites

Install packages in your Python environment:

```bash
pip install opencv-python numpy picamera2
```

On Raspberry Pi OS, Picamera2 also depends on system camera stack packages.

## Run Steps

Open terminal in this folder:

```bash
cd /home/federico/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/faceDetectionAndRecognition
```

### 1) Test camera

```bash
python3 test-camera.py
```

- Press `ESC` to quit.

### 2) Enroll a person

```bash
python3 enroll.py federico
```

Optional args:

```bash
python3 enroll.py federico --samples 12 --warmup 1.5 --delay 0.08
```

Result:
- Creates `known_faces/federico.npy`

### 3) Start live recognition

```bash
python3 recognize.py
```

Optional threshold tuning:

```bash
python3 recognize.py --threshold 0.45
```

- Higher threshold: stricter matching (fewer false positives)
- Lower threshold: easier matching (more false positives)

Press `ESC` to quit.

## Notes on Recognition Quality

- Enroll in stable lighting.
- Keep face centered and at similar distance during enrollment.
- Re-enroll if hairstyle, glasses, or lighting changes significantly.

## Troubleshooting

### Program exits or crashes (example exit code 134)

Try these checks:

1. Use `python3` instead of `python`.
2. Run without `sudo` first:

```bash
python3 test-camera.py
```

3. Verify camera is accessible and not used by another process.
4. Ensure OpenCV and Picamera2 are installed in the same environment.
5. Reboot if camera stack is in a bad state.

### No face recognized

- Make sure at least one `.npy` file exists in `known_faces/`.
- Enroll again with more samples (`--samples 12` or `--samples 15`).
- Try lowering threshold slightly (for example `--threshold 0.40`).
