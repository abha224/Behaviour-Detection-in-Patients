# main_dashboard.py
import cv2
import mediapipe as mp
import numpy as np
from collections import deque

# Import our custom modules
import behavior_detection as bd
import fatigue_detection as fd

# Initialize MediaPipe solutions for Pose and Face Mesh.
mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Open webcam capture
cap = cv2.VideoCapture(0)

# Initialize sliding window buffers (for waving & seizure detection)
window_size = 30  # Should match the value in behavior_detection.py
right_wrist_history = deque(maxlen=window_size)
left_wrist_history = deque(maxlen=window_size)

# For "missing person" detection (proxy for fall/out-of-frame)
MISSED_FRAMES_THRESHOLD = 15
missed_frames_count = 0

# Main dashboard loop
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame for a mirror view and convert to RGB
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame with MediaPipe Pose and Face Mesh.
    results_pose = pose.process(rgb_frame)
    results_face = face_mesh.process(rgb_frame)

    behavior_label = "Normal"
    fatigue_text = ""

    # ---------------------------
    # BEHAVIOR DETECTION (Pose)
    # ---------------------------
    if results_pose.pose_landmarks:
        landmarks = results_pose.pose_landmarks.landmark
        if bd.is_valid_pose(landmarks, visibility_thresh=0.5):
            missed_frames_count = 0
            waving_right = bd.detect_waving(landmarks, right_wrist_history, side='right')
            waving_left = bd.detect_waving(landmarks, left_wrist_history, side='left')
            seizure_detected = bd.detect_seizure(right_wrist_history, left_wrist_history)
            if seizure_detected:
                behavior_label = "Seizure Detected"
            elif waving_right or waving_left:
                behavior_label = "Waving for Help"
            else:
                behavior_label = "Normal"
            mp_drawing.draw_landmarks(frame, results_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        else:
            missed_frames_count += 1
            if missed_frames_count >= MISSED_FRAMES_THRESHOLD:
                behavior_label = "Person Missing / Fall Suspected"
            else:
                behavior_label = "Normal"
    else:
        missed_frames_count += 1
        if missed_frames_count >= MISSED_FRAMES_THRESHOLD:
            behavior_label = "Person Missing / Fall Suspected"
        else:
            behavior_label = "Normal"

    # ---------------------------
    # FATIGUE DETECTION (Face Mesh)
    # ---------------------------
    if results_face.multi_face_landmarks:
        face_landmarks = results_face.multi_face_landmarks[0]  # Use the first detected face.
        fatigue_score = fd.compute_fatigue(face_landmarks)
        if fatigue_score is not None:
            fatigue_text = f"Fatigue: {fatigue_score:.1f}%"
        else:
            fatigue_text = "Fatigue: N/A"
        mp_drawing.draw_landmarks(
            frame,
            face_landmarks,
            mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1)
        )
    else:
        fatigue_text = "Fatigue: N/A"

    # ---------------------------
    # DISPLAY THE DASHBOARD
    # ---------------------------
    cv2.putText(frame, behavior_label, (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, fatigue_text, (30, 90), cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 0, 0), 2, cv2.LINE_AA)
    cv2.imshow("Dashboard", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
