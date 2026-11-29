# Webcam Face and Eye Landmark Detection

A Python application that displays a mirrored webcam feed, detects one face
with MediaPipe Face Landmarker, draws the facial mesh, highlights eye landmarks,
and shows whether a face is currently detected.

## Setup

Use Python 3.10 or newer, then install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run

Start with the default camera (device index `0`):

```powershell
python app.py
```

The first launch downloads the official MediaPipe Face Landmarker model to
your user cache. To use a local model file instead, provide its path:

```powershell
python app.py --model C:\path\to\face_landmarker.task
```

If the default camera is unavailable, specify another device index:

```powershell
python app.py --camera 1
```

Press **Q** or **Esc** in the video window to exit. The application releases
the camera and closes its OpenCV windows on exit.
