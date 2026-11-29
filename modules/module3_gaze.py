"""Validate the saved calibration and show a live gaze dot.

Phase 1: six validation targets (NOT used in calibration). The gaze dot is
         hidden so the user is not tempted to chase it. Reports pixel error.
Phase 2: live gaze dot (smoothed). Press Q or Esc to quit.

Run after module2_calibration:
    py -m modules.module3_gaze
"""

import csv
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.module2_calibration import (  # noqa: E402
    CALIBRATION_FILE,
    create_landmarker,
    extract_eye_features,
    get_screen_size,
    predict_xy,
)

RESULTS_FILE = Path(CALIBRATION_FILE).parent / "validation_results.csv"

# Normalised (x, y) positions that differ from the 9 calibration points
VALIDATION_TARGETS = [
    (0.25, 0.25), (0.75, 0.25),
    (0.50, 0.30),
    (0.25, 0.75), (0.75, 0.75),
    (0.50, 0.70),
]

SETTLE_SECONDS = 1.0
COLLECT_SECONDS = 1.5
MIN_SAMPLES = 10
SMOOTHING_WINDOW = 5  # moving average length (Eq. 3.7)

WINDOW = "Adaptive Gaze - Validation"


class GazePredictor:
    """Reads webcam frames and predicts normalised screen position."""

    def __init__(self, cap, landmarker, model_x, model_y):
        self.cap = cap
        self.landmarker = landmarker
        self.model_x = model_x
        self.model_y = model_y
        self.last_ts = 0

    def step(self):
        """Return predicted (x, y) in 0..1, or None if no valid face."""
        ok, frame = self.cap.read()
        if not ok:
            return None
        frame = cv2.flip(frame, 1)  # same mirroring as calibration
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)
        self.last_ts = ts
        results = self.landmarker.detect_for_video(image, ts)
        if not results.face_landmarks:
            return None
        try:
            feats = extract_eye_features(results.face_landmarks[0])
        except ValueError:
            return None
        return predict_xy(self.model_x, self.model_y, feats)


def blank(width, height):
    return np.zeros((height, width, 3), dtype=np.uint8)


def put(screen, text, y, color=(255, 255, 255), scale=0.8):
    cv2.putText(screen, text, (40, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 2)


def wants_quit():
    return (cv2.waitKey(1) & 0xFF) in (ord("q"), 27)


def run_validation(predictor, width, height):
    rows = []
    total = len(VALIDATION_TARGETS)
    for i, (tx, ty) in enumerate(VALIDATION_TARGETS):
        target_px = np.array([tx * width, ty * height])

        while True:
            # Settle phase (not recorded)
            t0 = time.monotonic()
            while time.monotonic() - t0 < SETTLE_SECONDS:
                predictor.step()
                screen = blank(width, height)
                cv2.circle(screen, tuple(target_px.astype(int)), 18,
                           (0, 255, 255), -1)
                put(screen, f"Validation point {i + 1} of {total}", 60)
                put(screen, "Look at the yellow dot | Q to quit",
                    height - 40, scale=0.7)
                cv2.imshow(WINDOW, screen)
                if wants_quit():
                    return None

            # Collect phase
            preds = []
            t0 = time.monotonic()
            while time.monotonic() - t0 < COLLECT_SECONDS:
                p = predictor.step()
                if p is not None:
                    preds.append(p)
                screen = blank(width, height)
                cv2.circle(screen, tuple(target_px.astype(int)), 12,
                           (0, 255, 255), -1)
                put(screen, f"Validation point {i + 1} of {total}", 60)
                if p is None:
                    put(screen, "No face detected", 110, (0, 0, 255))
                cv2.imshow(WINDOW, screen)
                if wants_quit():
                    return None

            if len(preds) >= MIN_SAMPLES:
                break
            print(f"  Only {len(preds)} valid frames - retrying point {i + 1}")

        pred_px = np.median(np.array(preds), axis=0) * [width, height]
        dx, dy = pred_px - target_px
        err = float(np.hypot(dx, dy))
        rows.append((i + 1, target_px[0], target_px[1],
                     pred_px[0], pred_px[1], dx, dy, err))
        print(f"Point {i + 1}: target=({target_px[0]:.0f}, {target_px[1]:.0f}) "
              f"pred=({pred_px[0]:.0f}, {pred_px[1]:.0f}) "
              f"dx={dx:+.0f} dy={dy:+.0f} error={err:.0f}px")
    return rows


def report(rows, width, height):
    arr = np.array(rows)
    dx, dy, err = arr[:, 5], arr[:, 6], arr[:, 7]
    print("\n===== Validation results (unseen points) =====")
    print(f"Mean Euclidean error : {err.mean():.0f} px "
          f"({100 * err.mean() / np.hypot(width, height):.1f}% of diagonal)")
    print(f"Mean |x| error       : {np.abs(dx).mean():.0f} px "
          f"({100 * np.abs(dx).mean() / width:.1f}% of width)")
    print(f"Mean |y| error       : {np.abs(dy).mean():.0f} px "
          f"({100 * np.abs(dy).mean() / height:.1f}% of height)")

    with open(RESULTS_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point", "target_x", "target_y", "pred_x", "pred_y",
                    "dx", "dy", "error_px"])
        w.writerows(rows)
    print(f"Saved to {RESULTS_FILE}")


def run_live(predictor, width, height):
    history = deque(maxlen=SMOOTHING_WINDOW)
    while True:
        p = predictor.step()
        screen = blank(width, height)
        if p is None:
            history.clear()  # do not reuse stale coordinates
            put(screen, "No face detected", 60, (0, 0, 255))
        else:
            history.append(p)
            g = np.mean(history, axis=0)
            gx = int(np.clip(g[0], 0, 1) * (width - 1))
            gy = int(np.clip(g[1], 0, 1) * (height - 1))
            cv2.circle(screen, (gx, gy), 20, (0, 0, 255), -1)
            put(screen, "Live gaze (red dot)", 60)
        put(screen, "Press Q to quit", height - 40, scale=0.7)
        cv2.imshow(WINDOW, screen)
        if wants_quit():
            return


def main():
    if not Path(CALIBRATION_FILE).exists():
        print("No calibration found. Run: py -m modules.module2_calibration")
        return

    data = joblib.load(CALIBRATION_FILE)
    if "model_x" not in data or "model_y" not in data:
        print("Old calibration file found. Please run calibration again: "
              "py -m modules.module2_calibration")
        return
    width, height = get_screen_size()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN)

    try:
        with create_landmarker() as landmarker:
            predictor = GazePredictor(cap, landmarker,
                                      data["model_x"], data["model_y"])
            rows = run_validation(predictor, width, height)
            if rows is None:
                print("Cancelled.")
                return
            report(rows, width, height)
            print("\nLive gaze view - press Q to quit.")
            run_live(predictor, width, height)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


    