"""Display live face and eye landmarks from a webcam."""
import argparse
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

# Make the project folder importable when run as `py modules/module1_webcam.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

from modules.module2_calibration import extract_eye_features

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show webcam video with detected facial and eye landmarks."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="Path to a Face Landmarker model; downloaded automatically if omitted.",
    )
    return parser.parse_args()


def get_model_path(configured_path: Path | None) -> Path:
    if configured_path is not None:
        if not configured_path.is_file():
            raise FileNotFoundError(
                f"Face Landmarker model not found: {configured_path}"
            )
        return configured_path

    cache_root = Path(
        os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache"))
    )
    model_path = cache_root / "webcam-face-landmarks" / "face_landmarker.task"
    if model_path.is_file():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with urlopen(MODEL_URL, timeout=30) as response:
            with tempfile.NamedTemporaryFile(
                dir=model_path.parent, suffix=".tmp", delete=False
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                shutil.copyfileobj(response, temporary_file)
        temporary_path.replace(model_path)
    except (OSError, URLError) as error:
        raise RuntimeError(
            "Could not download the Face Landmarker model. Check your internet "
            "connection or provide a local file with --model."
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return model_path


def draw_connections(
    frame: np.ndarray,
    landmarks: Sequence[NormalizedLandmark],
    connections: Sequence[vision.FaceLandmarksConnections.Connection],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    height, width = frame.shape[:2]
    for connection in connections:
        start = landmarks[connection.start]
        end = landmarks[connection.end]
        start_point = (
            round(start.x * width),
            round(start.y * height),
        )
        end_point = (
            round(end.x * width),
            round(end.y * height),
        )
        cv2.line(frame, start_point, end_point, color, thickness, cv2.LINE_AA)


def main() -> None:
    args = parse_args()
    model_path = get_model_path(args.model)
    connections = vision.FaceLandmarksConnections
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    capture = cv2.VideoCapture(args.camera)
    try:
        if not capture.isOpened():
            raise RuntimeError(
                f"Could not open camera {args.camera}. Check the camera connection "
                "and try another --camera index."
            )

        with vision.FaceLandmarker.create_from_options(options) as face_landmarker:
            while True:
                success, frame = capture.read()
                if not success:
                    raise RuntimeError(
                        f"Could not read a frame from camera {args.camera}."
                    )

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                results = face_landmarker.detect_for_video(
                    image, int(time.monotonic() * 1000)
                )

                if results.face_landmarks:
                    for landmarks in results.face_landmarks:
                        features = extract_eye_features(landmarks)
                        print("Eye Features:", features)
                        draw_connections(
                            frame,
                            landmarks,
                            connections.FACE_LANDMARKS_TESSELATION,
                            (180, 180, 180),
                            1,
                        )
                        for eye_connections in (
                            connections.FACE_LANDMARKS_LEFT_EYE,
                            connections.FACE_LANDMARKS_RIGHT_EYE,
                        ):
                            draw_connections(
                                frame, landmarks, eye_connections, (0, 255, 0), 2
                            )
                    status = "Face detected"
                    status_color = (0, 255, 0)
                else:
                    status = "No face detected"
                    status_color = (0, 0, 255)

                cv2.putText(
                    frame,
                    status,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    status_color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Webcam Face and Eye Landmarks", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
