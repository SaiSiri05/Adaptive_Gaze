"""Module 4: Eye-feature extraction for fatigue estimation.

Computes, over a sliding time window:
    EAR (mean), blink rate, blink duration, PERCLOS
and can record them to a CSV together with an Alert/Fatigued label to build
the training dataset for the Random Forest classifier.

Run:
    py -m modules.module4_fatigue_features --participant P01 --session S1

Keys:
    B  re-measure personal baseline (eyes open, look at screen, 5 s)
    1  set label = Alert        2  set label = Fatigued
    R  start / stop recording   Q  quit
"""

import argparse
import csv
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.module2_calibration import create_landmarker  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = PROJECT_ROOT / "data" / "fatigue_features.csv"

# MediaPipe Face Mesh eye contour points, ordered p1..p6 as in Eq. 3.1
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

# ---- Definitions (document these in the report; tune on real data) --------
WINDOW_SECONDS = 60.0       # sliding window length
MIN_VALID_SECONDS = 30.0    # need this much valid data before reporting
BASELINE_SECONDS = 5.0      # personal open-eye EAR measurement
BLINK_RATIO = 0.75          # blink in progress if EAR < 0.75 * baseline
PERCLOS_RATIO = 0.35        # "closed" for PERCLOS if EAR < 0.35 * baseline
MIN_BLINK_S = 0.05          # shorter dips are treated as landmark noise
MAX_BLINK_S = 1.00          # longer closures are not counted as blinks
MAX_DT = 0.20               # cap per-frame time step (avoids gap artefacts)
RECORD_INTERVAL = 5.0       # seconds between recorded rows

CSV_HEADER = ["participant", "session", "kss", "timestamp", "label",
              "mean_ear", "blink_rate_per_min", "blink_duration_s",
              "perclos_pct", "valid_seconds", "baseline_ear"]


# --------------------------------------------------------------------------
# EAR (Eq. 3.1)
# --------------------------------------------------------------------------
def eye_aspect_ratio(landmarks, indices, width, height):
    """EAR for one eye. Uses PIXEL coordinates so the x/y aspect ratio of
    the image does not distort the ratio."""
    pts = np.array([[landmarks[i].x * width, landmarks[i].y * height]
                    for i in indices])
    p1, p2, p3, p4, p5, p6 = pts
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        raise ValueError("Invalid eye width")
    return (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2 * horizontal)


def mean_ear(landmarks, width, height):
    return (eye_aspect_ratio(landmarks, RIGHT_EYE, width, height) +
            eye_aspect_ratio(landmarks, LEFT_EYE, width, height)) / 2


# --------------------------------------------------------------------------
# Sliding-window feature tracker
# --------------------------------------------------------------------------
class BlinkFeatureTracker:
    """Turns a stream of (time, EAR) samples into windowed fatigue features."""

    def __init__(self, window=WINDOW_SECONDS):
        self.window = window
        self.baseline = None
        self._baseline_buf = []
        self.reset_window()

    def reset_window(self):
        self.samples = deque()      # (t, ear, dt)
        self.blinks = deque()       # (t_end, duration)
        self._closing_since = None
        self._prev_t = None

    # -- baseline ----------------------------------------------------------
    def start_baseline(self):
        self.baseline = None
        self._baseline_buf = []
        self.reset_window()

    def add_baseline_sample(self, ear):
        self._baseline_buf.append(ear)

    def finish_baseline(self):
        """Median is robust to the blinks that happen during measurement."""
        if len(self._baseline_buf) < 15:
            return False
        self.baseline = float(np.median(self._baseline_buf))
        return True

    # -- streaming update ---------------------------------------------------
    def update(self, t, ear):
        """ear=None means no valid face: the frame is skipped and any
        half-finished closure is discarded (never guessed)."""
        if self.baseline is None:
            return
        if ear is None:
            self._closing_since = None
            self._prev_t = None
            return

        dt = 0.0 if self._prev_t is None else min(t - self._prev_t, MAX_DT)
        self._prev_t = t
        self.samples.append((t, ear, dt))

        closing = ear < self.baseline * BLINK_RATIO
        if closing and self._closing_since is None:
            self._closing_since = t
        elif not closing and self._closing_since is not None:
            duration = t - self._closing_since
            if MIN_BLINK_S <= duration <= MAX_BLINK_S:
                self.blinks.append((t, duration))
            self._closing_since = None

        cutoff = t - self.window
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()
        while self.blinks and self.blinks[0][0] < cutoff:
            self.blinks.popleft()

    # -- features (Eq. 3.2, 3.9) ---------------------------------------------
    def features(self):
        """Dict of window features, or None if not enough valid data."""
        if self.baseline is None or not self.samples:
            return None
        valid = sum(dt for _, _, dt in self.samples)
        if valid < MIN_VALID_SECONDS:
            return None

        closed = sum(dt for _, ear, dt in self.samples
                     if ear < self.baseline * PERCLOS_RATIO)
        durations = [d for _, d in self.blinks]
        return {
            "mean_ear": float(np.mean([ear for _, ear, _ in self.samples])),
            "blink_rate_per_min": len(self.blinks) / valid * 60.0,
            "blink_duration_s": float(np.mean(durations)) if durations else 0.0,
            "perclos_pct": closed / valid * 100.0,
            "valid_seconds": valid,
        }


# --------------------------------------------------------------------------
# Live app
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--participant", default="P00",
                   help="Anonymous participant code (not a name).")
    p.add_argument("--session", default="S1")
    p.add_argument("--kss", type=int, default=None,
                   help="Optional self-rated sleepiness 1-9 (KSS) for this session.")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return p.parse_args()


def put(frame, text, y, color=(255, 255, 255), scale=0.6):
    cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 2, cv2.LINE_AA)


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(CSV_HEADER)
        writer.writerow(row)


def main():
    args = parse_args()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    tracker = BlinkFeatureTracker()
    tracker.start_baseline()
    baseline_t0 = None
    label = None
    recording = False
    last_record = 0.0
    rows_saved = 0
    last_ts = 0
    ear = None

    try:
        with create_landmarker() as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Could not read a frame from the camera.")
                    break
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                now = time.monotonic()
                ts = max(int(now * 1000), last_ts + 1)
                last_ts = ts
                results = landmarker.detect_for_video(image, ts)

                ear = None
                if results.face_landmarks:
                    try:
                        ear = mean_ear(results.face_landmarks[0], width, height)
                    except ValueError:
                        ear = None

                # ---- baseline phase -----------------------------------------
                if tracker.baseline is None:
                    if ear is not None:
                        if baseline_t0 is None:
                            baseline_t0 = now
                        tracker.add_baseline_sample(ear)
                    remaining = (BASELINE_SECONDS - (now - baseline_t0)
                                 if baseline_t0 else BASELINE_SECONDS)
                    put(frame, "Measuring baseline: look at the screen, "
                               "eyes open naturally", 30, (0, 255, 255))
                    put(frame, f"{max(remaining, 0):.1f}s", 60, (0, 255, 255))
                    if baseline_t0 and remaining <= 0:
                        if tracker.finish_baseline():
                            print(f"Baseline EAR = {tracker.baseline:.3f}")
                        else:
                            print("Not enough face frames - repeating baseline")
                            tracker.start_baseline()
                            baseline_t0 = None
                else:
                    tracker.update(now, ear)
                    feats = tracker.features()

                    b = tracker.baseline
                    put(frame, f"EAR {ear:.3f}" if ear is not None
                        else "No face detected", 30,
                        (0, 255, 0) if ear is not None else (0, 0, 255))
                    put(frame, f"baseline {b:.3f} | blink<{b * BLINK_RATIO:.3f}"
                               f" | closed<{b * PERCLOS_RATIO:.3f}", 55,
                        (200, 200, 200), 0.5)

                    if feats is None:
                        put(frame, "Collecting window... (need "
                                   f"{MIN_VALID_SECONDS:.0f}s of valid data)",
                            90, (0, 255, 255))
                    else:
                        put(frame, f"Mean EAR      : {feats['mean_ear']:.3f}", 90)
                        put(frame, f"Blink rate    : "
                                   f"{feats['blink_rate_per_min']:.1f} /min", 115)
                        put(frame, f"Blink duration: "
                                   f"{feats['blink_duration_s']:.2f} s", 140)
                        put(frame, f"PERCLOS       : "
                                   f"{feats['perclos_pct']:.1f} %", 165)

                        if recording and label and now - last_record >= RECORD_INTERVAL:
                            append_row(args.out, [
                                args.participant, args.session,
                                args.kss if args.kss is not None else "",
                                f"{time.time():.2f}", label,
                                f"{feats['mean_ear']:.4f}",
                                f"{feats['blink_rate_per_min']:.2f}",
                                f"{feats['blink_duration_s']:.3f}",
                                f"{feats['perclos_pct']:.2f}",
                                f"{feats['valid_seconds']:.1f}",
                                f"{b:.4f}"])
                            last_record = now
                            rows_saved += 1

                # ---- status bar ---------------------------------------------
                rec_text = (f"REC ({rows_saved} rows)" if recording else "not recording")
                put(frame, f"Label: {label or '-'} | {rec_text}",
                    height - 40, (0, 0, 255) if recording else (200, 200, 200))
                put(frame, "B baseline | 1 Alert | 2 Fatigued | R record | Q quit",
                    height - 15, (200, 200, 200), 0.5)
                cv2.imshow("Adaptive Gaze - Fatigue Features", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("b"):
                    tracker.start_baseline()
                    baseline_t0 = None
                elif key == ord("1"):
                    label = "Alert"
                elif key == ord("2"):
                    label = "Fatigued"
                elif key == ord("r"):
                    if label is None:
                        print("Set a label first (press 1 or 2).")
                    else:
                        recording = not recording
                        last_record = now
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if rows_saved:
            print(f"Saved {rows_saved} rows to {args.out}")


if __name__ == "__main__":
    main()