import cv2
import numpy as np
import time

from modules.module3_interaction import GazeInteraction

interaction = GazeInteraction()
interaction.adjust_target_size(1.5)

# Create a blank screen
frame = np.zeros((600, 800, 3), dtype=np.uint8)

while True:

    frame[:] = (30, 30, 30)

    # Simulated gaze coordinates (change these to test different targets)
    gaze_x = 375
    gaze_y = 425

    # Process gaze
    selected = interaction.process_gaze(gaze_x, gaze_y)

    # Draw targets and feedback
    frame = interaction.draw_targets(frame)
    frame = interaction.draw_dwell_feedback(frame)
    # Draw live gaze cursor
    #frame = interaction.draw_gaze_cursor(frame, gaze_x, gaze_y) (for smoothening we replaced with below code)
    frame = interaction.draw_gaze_cursor(
        frame,
        *interaction.smoothed_gaze
    )

    # Display simulated gaze position
    cv2.circle(frame, (gaze_x, gaze_y), 8, (0, 255, 255), -1)

    if selected:
        print(f"Target {selected} selected!")

    cv2.imshow("Adaptive Gaze - Module 3 Test", frame)

    key = cv2.waitKey(30) & 0xFF

    if key == ord('p'):
        paused = interaction.toggle_pause()

        if paused:
            print("Gaze interaction PAUSED")
        else:
            print("Gaze interaction RESUMED")

    if key == ord('q'):
        break

cv2.destroyAllWindows()