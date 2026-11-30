"""Module 3: Gaze-based dwell selection.

Shows large on-screen targets. Looking at a target for DWELL seconds selects
it; a progress bar fills while you dwell. Uses the saved calibration.

Run after module2_calibration:
    py -m modules.module3_dwell

Keys:  + / -  dwell time    L  switch layout (3x2 / 3x1)
       G  show/hide gaze dot    C  clear selections / reset    Q  quit
"""

import sys
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.module2_calibration import (  # noqa: E402
    CALIBRATION_FILE,
    create_landmarker,
    get_screen_size,
)
from modules.module3_gaze import GazePredictor  # noqa: E402

WINDOW = "Adaptive Gaze - Dwell Selection"
FONT = cv2.FONT_HERSHEY_SIMPLEX

LABELS = ["YES", "NO", "HELP", "WATER", "FOOD", "REST"]
LAYOUTS = {"3x2": (2, 3), "3x1": (1, 3)}   # (rows, cols)

DWELL_SECONDS = 1.5       # baseline d0 (Eq. 3.11)
DWELL_MIN, DWELL_MAX = 0.5, 4.0
GRACE_SECONDS = 0.3       # short glance-away tolerance before progress resets
COOLDOWN_SECONDS = 1.0    # pause after a selection (avoids repeat triggering)
FLASH_SECONDS = 1.0
TARGET_SCALE = 0.85       # baseline w0: fraction of each grid cell filled
HIT_MARGIN = 25           # px of forgiveness around each target
SMOOTHING_WINDOW = 5      # moving average over last k gaze estimates


# --------------------------------------------------------------------------
# Layout and hit testing
# --------------------------------------------------------------------------
def build_tiles(width, height, rows, cols, scale=TARGET_SCALE):
    """Return a list of (x0, y0, x1, y1, label) target rectangles."""
    area_x0, area_x1 = int(width * 0.03), int(width * 0.97)
    area_y0, area_y1 = int(height * 0.12), int(height * 0.86)
    cell_w = (area_x1 - area_x0) / cols
    cell_h = (area_y1 - area_y0) / rows
    tiles = []
    for r in range(rows):
        for c in range(cols):
            cx = area_x0 + (c + 0.5) * cell_w
            cy = area_y0 + (r + 0.5) * cell_h
            w, h = cell_w * scale, cell_h * scale
            label = LABELS[r * cols + c]
            tiles.append((int(cx - w / 2), int(cy - h / 2),
                          int(cx + w / 2), int(cy + h / 2), label))
    return tiles


def hit_test(tiles, gx, gy):
    """Index of the target under the gaze point (with margin), else None."""
    for i, (x0, y0, x1, y1, _) in enumerate(tiles):
        if (x0 - HIT_MARGIN <= gx <= x1 + HIT_MARGIN and
                y0 - HIT_MARGIN <= gy <= y1 + HIT_MARGIN):
            return i
    return None


# --------------------------------------------------------------------------
# Dwell logic (Eq. 3.8)
# --------------------------------------------------------------------------
class DwellController:
    def __init__(self, dwell=DWELL_SECONDS, grace=GRACE_SECONDS,
                 cooldown=COOLDOWN_SECONDS):
        self.dwell = dwell
        self.grace = grace
        self.cooldown = cooldown
        self.cooldown_until = 0.0
        self.reset()

    def reset(self):
        self.current = None
        self.start = None
        self.last_inside = None

    def update(self, target, now):
        """target: index of the target under gaze, or None.
        Returns (progress 0..1, selected index or None)."""
        if now < self.cooldown_until:
            self.reset()
            return 0.0, None

        if target is None:
            if self.current is not None and now - self.last_inside > self.grace:
                self.reset()
        elif target != self.current:
            self.current = target       # switched target: restart the timer
            self.start = now
            self.last_inside = now
        else:
            self.last_inside = now

        if self.current is None:
            return 0.0, None

        progress = (now - self.start) / self.dwell
        if progress >= 1.0:
            selected = self.current
            self.reset()
            self.cooldown_until = now + self.cooldown
            return 1.0, selected
        return progress, None


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def draw_text_centered(frame, text, rect, scale, color, thickness=3):
    x0, y0, x1, y1 = rect
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(frame, text, ((x0 + x1) // 2 - tw // 2,
                              (y0 + y1) // 2 + th // 2),
                FONT, scale, color, thickness, cv2.LINE_AA)


def draw_ui(frame, tiles, ctrl, progress, flash_index, flash_until,
            selections, gaze_px, show_gaze, layout_name, face_ok, now):
    height, width = frame.shape[:2]

    for i, (x0, y0, x1, y1, label) in enumerate(tiles):
        flashing = (i == flash_index and now < flash_until)
        bg = (0, 140, 0) if flashing else (55, 55, 55)
        cv2.rectangle(frame, (x0, y0), (x1, y1), bg, -1)

        if i == ctrl.current and progress > 0:       # dwell progress fill
            fill_h = int((y1 - y0) * min(progress, 1.0))
            cv2.rectangle(frame, (x0, y1 - fill_h), (x1, y1),
                          (0, 170, 255), -1)

        border = (0, 255, 255) if i == ctrl.current else (140, 140, 140)
        cv2.rectangle(frame, (x0, y0), (x1, y1), border, 3)
        draw_text_centered(frame, label, (x0, y0, x1, y1),
                           max((y1 - y0) / 140, 1.2), (255, 255, 255))

    if show_gaze and gaze_px is not None:
        cv2.circle(frame, (int(gaze_px[0]), int(gaze_px[1])), 12,
                   (255, 255, 0), 2)

    # Header: recent selections
    recent = "  >  ".join(selections) if selections else "(none yet)"
    cv2.putText(frame, f"Selected: {recent}", (30, 50), FONT, 1,
                (255, 255, 255), 2, cv2.LINE_AA)
    if not face_ok:
        cv2.putText(frame, "No face detected - selection paused",
                    (30, 90), FONT, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

    # Footer: controls and current settings
    cv2.putText(
        frame,
        f"Dwell {ctrl.dwell:.2f}s | Layout {layout_name} | "
        "+/- dwell  L layout  G gaze dot  C clear  Q quit",
        (30, height - 30), FONT, 0.65, (200, 200, 200), 2, cv2.LINE_AA)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    import mediapipe  # noqa: F401  (ensures a clear error if missing)

    if not Path(CALIBRATION_FILE).exists():
        print("No calibration found. Run: py -m modules.module2_calibration")
        return
    data = joblib.load(CALIBRATION_FILE)
    if "model_x" not in data or "model_y" not in data:
        print("Old calibration file. Run: py -m modules.module2_calibration")
        return

    width, height = get_screen_size()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN)

    layout_name = "3x2"
    tiles = build_tiles(width, height, *LAYOUTS[layout_name])
    ctrl = DwellController()
    history = deque(maxlen=SMOOTHING_WINDOW)
    selections = deque(maxlen=5)
    flash_index, flash_until = None, 0.0
    show_gaze = True
    progress = 0.0

    try:
        with create_landmarker() as landmarker:
            predictor = GazePredictor(cap, landmarker,
                                      data["model_x"], data["model_y"])
            while True:
                now = time.monotonic()
                p = predictor.step()
                gaze_px = None

                if p is None:
                    # Lost face: suspend activation, never reuse stale coords
                    history.clear()
                    ctrl.reset()
                    progress = 0.0
                    face_ok = False
                else:
                    face_ok = True
                    history.append(p)
                    g = np.mean(history, axis=0)
                    gaze_px = (g[0] * (width - 1), g[1] * (height - 1))
                    target = hit_test(tiles, *gaze_px)
                    progress, selected = ctrl.update(target, now)
                    if selected is not None:
                        label = tiles[selected][4]
                        selections.append(label)
                        flash_index = selected
                        flash_until = now + FLASH_SECONDS
                        print(f"Selected: {label}")

                frame = np.zeros((height, width, 3), dtype=np.uint8)
                draw_ui(frame, tiles, ctrl, progress, flash_index,
                        flash_until, selections, gaze_px, show_gaze,
                        layout_name, face_ok, now)
                cv2.imshow(WINDOW, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key in (ord("+"), ord("=")):
                    ctrl.dwell = min(DWELL_MAX, ctrl.dwell + 0.25)
                elif key in (ord("-"), ord("_")):
                    ctrl.dwell = max(DWELL_MIN, ctrl.dwell - 0.25)
                elif key == ord("g"):
                    show_gaze = not show_gaze
                elif key == ord("c"):
                    selections.clear()
                    ctrl.reset()
                elif key == ord("l"):
                    layout_name = "3x1" if layout_name == "3x2" else "3x2"
                    tiles = build_tiles(width, height, *LAYOUTS[layout_name])
                    ctrl.reset()
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()