# behavior_detection.py
import numpy as np
from collections import deque

# These functions assume that you already have MediaPipe's pose landmarks.
# Note: Landmark indices follow MediaPipe's BlazePose numbering.

# Parameters used in detection
window_size = 30  # Number of frames for sliding window (should match main if needed)
SEIZURE_STD_THRESHOLD = 0.05

def is_valid_pose(landmarks, visibility_thresh=0.5):
    """
    Checks if the pose detection is valid by looking at the visibility of key landmarks.
    Key indices: 11 (left shoulder), 12 (right shoulder), 23 (left hip), 24 (right hip)
    """
    key_indices = [11, 12, 23, 24]
    visibilities = [landmarks[i].visibility for i in key_indices if i < len(landmarks)]
    avg_visibility = np.mean(visibilities) if visibilities else 0
    return avg_visibility >= visibility_thresh

def detect_waving(landmarks, wrist_history, side='right'):
    """
    Detect waving using one arm's landmarks.
      - Right side: use wrist (16) and shoulder (12).
      - Left side: use wrist (15) and shoulder (11).
    The function appends the wrist's x-coordinate into the sliding window (wrist_history).
    If the standard deviation of wrist_history exceeds a threshold, returns True.
    """
    try:
        if side == 'right':
            wrist = landmarks[16]
            shoulder = landmarks[12]
        else:
            wrist = landmarks[15]
            shoulder = landmarks[11]
    except Exception:
        return False

    # Check if the hand is raised (lower y means higher on the image)
    if wrist.y < shoulder.y:
        wrist_history.append(wrist.x)
        if len(wrist_history) == window_size:
            std_dev = np.std(wrist_history)
            if std_dev > 0.02:  # heuristic threshold
                return True
    else:
        wrist_history.clear()
    return False

def detect_seizure(right_history, left_history):
    """
    A rudimentary seizure detection heuristic:
      - If both wrists (tracked in right_history and left_history) show high horizontal variability,
        then flag as seizure.
    """
    if len(right_history) == window_size and len(left_history) == window_size:
        std_right = np.std(right_history)
        std_left = np.std(left_history)
        if std_right > SEIZURE_STD_THRESHOLD and std_left > SEIZURE_STD_THRESHOLD:
            return True
    return False
