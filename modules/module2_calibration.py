"""Module 2: Nine-point calibration with webcam feature collection.

Shows nine targets, records eye features while the user looks at each one,
fits separate Ridge models for screen X and screen Y, prints a leave-one-out
error estimate, and saves the calibration.

Run from the project folder:
    py -m modules.module2_calibration
"""

import time
import tkinter as tk
from pathlib import Path
from urllib.request import urlopen

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
CALIBRATION_FILE = PROJECT_ROOT / "calibration_model.joblib"

SETTLE_SECONDS = 1.0     # time to move the eyes to the dot (not recorded)
COLLECT_SECONDS = 1.5    # time during which features are recorded
MIN_SAMPLES = 10         # minimum valid frames needed per point
RIDGE_ALPHA = 0.1

# Feature vector layout returned by extract_eye_features:
# 0 left_iris_x   1 left_iris_y   2 right_iris_x   3 right_iris_y
# 4 left_iris_y normalised by eye width   5 same, right eye
# 6 head-pitch proxy (nose position between forehead and chin)
X_COLS = [0, 2]
Y_COLS = [1, 3, 4, 5, 6]


# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------
def extract_eye_features(landmarks):
    """
    Extract iris and head-pitch features from MediaPipe Face Landmarker output
    (478 landmarks, including iris landmarks).

    Returns a 7-value array, see the layout comment above.
    """
    if len(landmarks) < 478:
        raise ValueError(
            f"Expected 478 landmarks, received {len(landmarks)}. "
            "Check whether iris landmarks are available."
        )

    def get_point(index):
        return np.array(
            [landmarks[index].x, landmarks[index].y], dtype=np.float64
        )

    def get_iris_center(indices):
        return np.mean([get_point(i) for i in indices], axis=0)

    def normalize_iris(iris, left_corner, right_corner,
                       upper_point, lower_point):
        x_min = min(left_corner[0], right_corner[0])
        x_max = max(left_corner[0], right_corner[0])
        y_min = min(upper_point[1], lower_point[1])
        y_max = max(upper_point[1], lower_point[1])

        width = x_max - x_min
        height = y_max - y_min
        if width < 1e-6 or height < 1e-6:
            raise ValueError("Invalid eye dimensions")

        rel_x = (iris[0] - x_min) / width
        rel_y = (iris[1] - y_min) / height
        # Vertical offset from the eye-corner line, scaled by eye WIDTH.
        # Width does not collapse during blinks, so this is more stable.
        corner_y = (left_corner[1] + right_corner[1]) / 2
        rel_y_w = (iris[1] - corner_y) / width
        return rel_x, rel_y, rel_y_w

    left_iris = get_iris_center([468, 469, 470, 471, 472])
    left_x, left_y, left_yw = normalize_iris(
        left_iris, get_point(33), get_point(133),
        get_point(159), get_point(145),
    )

    right_iris = get_iris_center([473, 474, 475, 476, 477])
    right_x, right_y, right_yw = normalize_iris(
        right_iris, get_point(362), get_point(263),
        get_point(386), get_point(374),
    )

    # Head-pitch proxy: where the nose tip sits between forehead and chin
    nose, forehead, chin = get_point(1), get_point(10), get_point(152)
    face_height = chin[1] - forehead[1]
    if abs(face_height) < 1e-6:
        raise ValueError("Invalid face dimensions")
    pitch = (nose[1] - forehead[1]) / face_height

    return np.array(
        [left_x, left_y, right_x, right_y, left_yw, right_yw, pitch],
        dtype=np.float64,
    )


# --------------------------------------------------------------------------
# Gaze mapping (separate models for X and Y)
# --------------------------------------------------------------------------
def fit_models(X, Y):
    """Fit one Ridge model for screen x and one for screen y."""
    model_x = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    model_y = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    model_x.fit(X[:, X_COLS], Y[:, 0])
    model_y.fit(X[:, Y_COLS], Y[:, 1])
    return model_x, model_y


def predict_xy(model_x, model_y, feats):
    """Predict normalised (x, y) screen position, clipped to 0..1."""
    f = np.asarray(feats, dtype=np.float64).reshape(1, -1)
    x = model_x.predict(f[:, X_COLS])[0]
    y = model_y.predict(f[:, Y_COLS])[0]
    return np.clip(np.array([x, y]), 0.0, 1.0)


def leave_one_out_error(X, Y, width, height):
    """Pixel error when each calibration point is predicted by a model
    trained on the other points (a rough, pessimistic accuracy estimate)."""
    errors = []
    for k in range(len(X)):
        keep = [j for j in range(len(X)) if j != k]
        mx, my = fit_models(X[keep], Y[keep])
        p = predict_xy(mx, my, X[k])
        errors.append(np.hypot((p[0] - Y[k, 0]) * width,
                               (p[1] - Y[k, 1]) * height))
    return np.array(errors)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def get_screen_size():
    """Get the actual laptop screen resolution."""
    root = tk.Tk()
    root.withdraw()
    width = root.winfo_screenwidth()
    height = root.winfo_screenheight()
    root.destroy()
    return width, height


def get_calibration_points(width, height):
    """Nine calibration targets (3 x 3 grid): list of (x, y, name)."""
    xs = [0.08, 0.50, 0.92]
    ys = [0.10, 0.50, 0.90]
    names_x = ["Left", "Centre", "Right"]
    names_y = ["Top", "Middle", "Bottom"]
    points = []
    for yi, yf in enumerate(ys):
        for xi, xf in enumerate(xs):
            points.append((int(width * xf), int(height * yf),
                           f"{names_y[yi]} {names_x[xi]}"))
    return points


def ensure_model():
    """Download the face landmarker model if it is not already present."""
    if MODEL_PATH.exists():
        return
    print(f"Downloading face_landmarker.task to {MODEL_PATH} ...")
    with urlopen(MODEL_URL) as response:
        MODEL_PATH.write_bytes(response.read())


def create_landmarker():
    ensure_model()
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)


def draw_screen(width, height, point, title, subtitle, status, radius):
    screen = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.circle(screen, point, radius, (0, 255, 0), -1)
    cv2.circle(screen, point, 3, (0, 0, 0), -1)
    cv2.putText(screen, title, (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(screen, subtitle, (40, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if status:
        cv2.putText(screen, status, (40, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(screen, "Keep your head still | Q to quit",
                (40, height - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return screen


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------
def run_calibration():
    width, height = get_screen_size()
    points = get_calibration_points(width, height)
    total = len(points)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return None

    window_name = "Adaptive Gaze - Calibration"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN)

    print(f"Starting {total}-point calibration...")
    print(f"Screen resolution: {width} x {height}")

    X, Y = [], []
    last_ts = 0

    def read_features():
        """Read one frame; return features or None if no valid face."""
        nonlocal last_ts
        ok, frame = cap.read()
        if not ok:
            return None
        frame = cv2.flip(frame, 1)  # same mirroring as Module 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), last_ts + 1)
        last_ts = ts
        results = landmarker.detect_for_video(image, ts)
        if not results.face_landmarks:
            return None
        try:
            return extract_eye_features(results.face_landmarks[0])
        except ValueError:
            return None

    def cancelled():
        key = cv2.waitKey(1) & 0xFF
        return key in (ord("q"), 27)

    with create_landmarker() as landmarker:
        for i, (x, y, name) in enumerate(points):
            title = f"Look at the {name} point"
            subtitle = f"Point {i + 1} of {total}"

            while True:  # repeat this point until enough samples
                # Phase 1: settle (dot shrinks, nothing recorded)
                t0 = time.monotonic()
                while time.monotonic() - t0 < SETTLE_SECONDS:
                    progress = (time.monotonic() - t0) / SETTLE_SECONDS
                    radius = int(25 - 12 * progress)
                    read_features()  # keep the camera stream flowing
                    cv2.imshow(window_name, draw_screen(
                        width, height, (x, y), title, subtitle, "", radius))
                    if cancelled():
                        print("Calibration cancelled.")
                        cap.release()
                        cv2.destroyAllWindows()
                        return None

                # Phase 2: collect features while the user fixates
                samples = []
                t0 = time.monotonic()
                while time.monotonic() - t0 < COLLECT_SECONDS:
                    feats = read_features()
                    if feats is not None:
                        samples.append(feats)
                    status = "" if feats is not None else "No face detected"
                    cv2.imshow(window_name, draw_screen(
                        width, height, (x, y), title, subtitle, status, 12))
                    if cancelled():
                        print("Calibration cancelled.")
                        cap.release()
                        cv2.destroyAllWindows()
                        return None

                if len(samples) >= MIN_SAMPLES:
                    break
                print(f"  Only {len(samples)} valid frames - retrying {name}")

            # Median is robust to blinks / outlier frames
            features = np.median(np.array(samples), axis=0)
            X.append(features)
            Y.append([x / width, y / height])  # normalised 0..1
            print(f"{name}: screen=({x}, {y}) ({len(samples)} frames)")

    cap.release()
    cv2.destroyAllWindows()

    # ----------------------------------------------------------------------
    # Fit and evaluate
    # ----------------------------------------------------------------------
    X = np.array(X)
    Y = np.array(Y)
    model_x, model_y = fit_models(X, Y)

    train_pred = np.array([predict_xy(model_x, model_y, f) for f in X])
    train_err = np.hypot((train_pred[:, 0] - Y[:, 0]) * width,
                         (train_pred[:, 1] - Y[:, 1]) * height)
    print(f"Fit error on calibration points : mean {train_err.mean():.0f} px")

    loo = leave_one_out_error(X, Y, width, height)
    print(f"Leave-one-out error (more honest): mean {loo.mean():.0f} px "
          f"({100 * loo.mean() / np.hypot(width, height):.1f}% of diagonal)")

    joblib.dump(
        {"model_x": model_x, "model_y": model_y,
         "screen_width": width, "screen_height": height,
         "features": X, "targets": Y},
        CALIBRATION_FILE,
    )
    print(f"Calibration saved to {CALIBRATION_FILE}")
    print("Calibration completed!")
    return model_x, model_y


if __name__ == "__main__":
    run_calibration()