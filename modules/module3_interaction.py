import cv2
import time

class GazeInteraction:

    def __init__(self):
        self.dwell_time = 2.0
        self.current_target = None
        self.dwell_start = None
        self.selected_target = None
        self.selection_locked = False
        self.is_paused = False

        self.targets = {
            "YES": (100, 150, 300, 300),
            "NO": (450, 150, 650, 300),
            "HELP": (275, 350, 475, 500)
        }
        self.target_scale = 1.0
        self.gaze_history = []
        self.smoothing_window = 5

    def draw_targets(self, frame):
        for name, (x1, y1, x2, y2) in self.targets.items():

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            half_width = int((x2 - x1) * self.target_scale / 2)
            half_height = int((y2 - y1) * self.target_scale / 2)

            new_x1 = center_x - half_width
            new_y1 = center_y - half_height
            new_x2 = center_x + half_width
            new_y2 = center_y + half_height

            if name == self.selected_target:
                color = (0, 255, 0)
            elif name == self.current_target:
                color = (0, 255, 255)
            else:
                color = (255, 0, 0)

            cv2.rectangle(
                frame,
                (new_x1, new_y1),
                (new_x2, new_y2),
                color,
                2
            )

            text_size = cv2.getTextSize(
                name,
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                2
            )[0]

            text_x = new_x1 + (new_x2 - new_x1 - text_size[0]) // 2
            text_y = new_y1 + (new_y2 - new_y1 + text_size[1]) // 2

            cv2.putText(
                frame,
                name,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2
            )

        return frame

    def draw_gaze_cursor(self, frame, gaze_x, gaze_y):

        cv2.circle(
            frame,
            (int(gaze_x), int(gaze_y)),
            10,
            (0, 255, 255),
            -1
        )

        cv2.circle(
            frame,
            (int(gaze_x), int(gaze_y)),
            15,
            (255, 255, 255),
            2
        )

        return frame

    def get_target(self, gaze_x, gaze_y):

        for name in self.targets:

            x1, y1, x2, y2 = self.get_scaled_target_bounds(name)

            if x1 <= gaze_x <= x2 and y1 <= gaze_y <= y2:
                return name

        return None

    def process_gaze(self, gaze_x, gaze_y):
        if self.is_paused:
            return None
        
        gaze_x, gaze_y = self.smooth_gaze(gaze_x, gaze_y)

        target = self.get_target(gaze_x, gaze_y)

        # If gaze moves outside all targets, reset the lock
        if target is None:
            self.current_target = None
            self.dwell_start = None
            self.selection_locked = False
            return None

        # Prevent another selection until the user looks away
        if self.selection_locked:
            return None

        # Start a new dwell timer when entering a target
        if target != self.current_target:
            self.current_target = target
            self.dwell_start = time.time()

        elapsed_time = time.time() - self.dwell_start

        # Select after the dwell duration
        if elapsed_time >= self.dwell_time:
            self.selected_target = target
            self.selection_locked = True
            self.current_target = None
            self.dwell_start = None
            return target

        return None

    def toggle_pause(self):

        self.is_paused = not self.is_paused

        # Reset dwell tracking when pausing
        if self.is_paused:
            self.current_target = None
            self.dwell_start = None

        return self.is_paused
    
    def adjust_target_size(self, scale):

        if scale < 0.5 or scale > 2.0:
            print("Target size must be between 0.5 and 2.0")
            return

        self.target_scale = scale

        print(f"Target size adjusted to {scale}x")

    def get_scaled_target_bounds(self, name):

        x1, y1, x2, y2 = self.targets[name]

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        half_width = int((x2 - x1) * self.target_scale / 2)
        half_height = int((y2 - y1) * self.target_scale / 2)

        return (
            center_x - half_width,
            center_y - half_height,
            center_x + half_width,
            center_y + half_height
        )

    def smooth_gaze(self, gaze_x, gaze_y):

        self.gaze_history.append((gaze_x, gaze_y))

        # Keep only the most recent five positions
        if len(self.gaze_history) > self.smoothing_window:
            self.gaze_history.pop(0)

        # Calculate average gaze coordinates
        avg_x = sum(point[0] for point in self.gaze_history) / len(self.gaze_history)
        avg_y = sum(point[1] for point in self.gaze_history) / len(self.gaze_history)

        self.smoothed_gaze = (int(avg_x), int(avg_y))

        return self.smoothed_gaze

    def draw_dwell_feedback(self, frame):

        if self.current_target is not None and self.dwell_start is not None:

            elapsed = time.time() - self.dwell_start
            progress = min(elapsed / self.dwell_time, 1.0)
            percentage = int(progress * 100)

            x1, y1, x2, y2 = self.get_scaled_target_bounds(
                self.current_target
            )

            cv2.rectangle(
                frame,
                (x1, y2 + 10),
                (x1 + int((x2 - x1) * progress), y2 + 20),
                (0, 255, 0),
                -1
            )

            cv2.putText(
                frame,
                f"Dwell: {percentage}%",
                (x1, y2 + 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )
        if self.selected_target is not None:

            cv2.putText(
                frame,
                f"Message Selected: {self.selected_target}",
                (300, 550),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

        return frame

    