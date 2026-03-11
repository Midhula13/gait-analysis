import cv2
import mediapipe as mp
import numpy as np
import time

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

step_count = 0
prev_distance = 0
threshold = 30

start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    if result.pose_landmarks:
        mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        landmarks = result.pose_landmarks.landmark

        h, w, _ = frame.shape

        # Left and right ankle positions
        left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE]
        right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE]

        lx, ly = int(left_ankle.x * w), int(left_ankle.y * h)
        rx, ry = int(right_ankle.x * w), int(right_ankle.y * h)

        # Draw ankle points
        cv2.circle(frame, (lx, ly), 8, (0, 0, 255), -1)
        cv2.circle(frame, (rx, ry), 8, (255, 0, 0), -1)

        # Distance between ankles
        distance = np.linalg.norm(np.array([lx, ly]) - np.array([rx, ry]))

        # Step detection logic
        if abs(distance - prev_distance) > threshold:
            step_count += 1

        prev_distance = distance

    # Calculate walking speed
    elapsed_time = time.time() - start_time
    speed = step_count / elapsed_time if elapsed_time > 0 else 0

    # Display results
    cv2.putText(frame, f"Steps: {step_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f"Speed: {speed:.2f} steps/sec", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Gait Analysis", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
 