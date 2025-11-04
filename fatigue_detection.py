# fatigue_detection.py
import numpy as np

def compute_distance(p1, p2):
    """Compute Euclidean distance between two points (each a 2D [x, y])."""
    return np.linalg.norm(np.array(p1) - np.array(p2))

def compute_EAR(face_landmarks, eye='left'):
    """
    Compute the Eye Aspect Ratio (EAR) for one eye.
    For left eye: use indices [33, 160, 158, 133, 153, 144].
    For right eye: use indices [362, 385, 387, 263, 373, 380].
    EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    """
    if eye == 'left':
        indices = [33, 160, 158, 133, 153, 144]
    else:
        indices = [362, 385, 387, 263, 373, 380]
    try:
        p1 = [face_landmarks.landmark[indices[0]].x, face_landmarks.landmark[indices[0]].y]
        p2 = [face_landmarks.landmark[indices[1]].x, face_landmarks.landmark[indices[1]].y]
        p3 = [face_landmarks.landmark[indices[2]].x, face_landmarks.landmark[indices[2]].y]
        p4 = [face_landmarks.landmark[indices[3]].x, face_landmarks.landmark[indices[3]].y]
        p5 = [face_landmarks.landmark[indices[4]].x, face_landmarks.landmark[indices[4]].y]
        p6 = [face_landmarks.landmark[indices[5]].x, face_landmarks.landmark[indices[5]].y]
    except Exception:
        return None
    ear = (compute_distance(p2, p6) + compute_distance(p3, p5)) / (2.0 * compute_distance(p1, p4) + 1e-6)
    return ear

def compute_MAR(face_landmarks):
    """
    Compute the Mouth Aspect Ratio (MAR) using:
      - Left mouth corner: landmark 61
      - Right mouth corner: landmark 291
      - Upper lip: landmark 13
      - Lower lip: landmark 14
    MAR = vertical_distance / horizontal_distance
    """
    try:
        p_left = [face_landmarks.landmark[61].x, face_landmarks.landmark[61].y]
        p_right = [face_landmarks.landmark[291].x, face_landmarks.landmark[291].y]
        p_top = [face_landmarks.landmark[13].x, face_landmarks.landmark[13].y]
        p_bottom = [face_landmarks.landmark[14].x, face_landmarks.landmark[14].y]
    except Exception:
        return None
    vertical_dist = compute_distance(p_top, p_bottom)
    horizontal_dist = compute_distance(p_left, p_right)
    mar = vertical_dist / (horizontal_dist + 1e-6)
    return mar

def compute_fatigue(face_landmarks, EAR_THRESHOLD=0.25, MAR_THRESHOLD=0.5):
    """
    Compute a simple fatigue score based on:
      - Eye Aspect Ratio (EAR): lower than EAR_THRESHOLD indicates eyes are closed.
      - Mouth Aspect Ratio (MAR): higher than MAR_THRESHOLD may indicate a yawn.
    The final fatigue score is a percentage computed as a weighted combination of both metrics.
    """
    left_EAR = compute_EAR(face_landmarks, eye='left')
    right_EAR = compute_EAR(face_landmarks, eye='right')
    avg_EAR = None
    if left_EAR is not None and right_EAR is not None:
        avg_EAR = (left_EAR + right_EAR) / 2.0
    mar = compute_MAR(face_landmarks)
    if avg_EAR is not None and mar is not None:
        # Compute fatigue components:
        eye_fatigue = max(0, (EAR_THRESHOLD - avg_EAR) / EAR_THRESHOLD)
        yawn_fatigue = max(0, (mar - MAR_THRESHOLD) / (1 - MAR_THRESHOLD))
        fatigue_score = (eye_fatigue * 0.5 + yawn_fatigue * 0.5) * 100
        return fatigue_score
    else:
        return None
