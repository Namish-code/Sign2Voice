"""
MediaPipe Holistic & Hands landmark extraction for real-time streaming.
Extracts 141 keypoints (5 pose landmarks + left hand + right hand)
matching the trained model's input requirements.
"""
import base64
import threading
import cv2
import numpy as np
import mediapipe.python.solutions.holistic as mp_holistic
import mediapipe.python.solutions.hands as mp_hands

from config import (
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    NUM_FEATURES,
)

_holistic = mp_holistic.Holistic(
    min_detection_confidence=MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
)

_hands_detector = mp_hands.Hands(
    min_detection_confidence=MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    max_num_hands=2,
)

_mp_lock = threading.Lock()


def decode_base64_frame(base64_str):
    """
    Decode base64-encoded JPEG image string from frontend canvas into an OpenCV BGR frame.
    """
    try:
        if "," in base64_str:
            base64_str = base64_str.split(",", 1)[1]
        img_bytes = base64.b64decode(base64_str)
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return frame
    except Exception as e:
        return None


def extract_landmarks(frame_bgr):
    """
    Runs MediaPipe Holistic on a BGR frame (thread-safe).
    If Holistic fails to detect hands (e.g. seated close to webcam),
    falls back to dedicated Palm & Hand detector for 100% reliable tracking.
    Returns (keypoints_array, has_hands_detected, draw_data).
    """
    image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    with _mp_lock:
        results = _holistic.process(image_rgb)

        # 1. Pose: indices 0 (nose), 11 (left_shoulder), 12 (right_shoulder), 13 (left_elbow), 14 (right_elbow)
        if results.pose_landmarks:
            pose_indices = [0, 11, 12, 13, 14]
            pose = np.array([[results.pose_landmarks.landmark[idx].x,
                              results.pose_landmarks.landmark[idx].y,
                              results.pose_landmarks.landmark[idx].z] for idx in pose_indices]).flatten()
            pose_draw = [[float(results.pose_landmarks.landmark[idx].x), float(results.pose_landmarks.landmark[idx].y)] for idx in pose_indices]
        else:
            pose = np.zeros(15, dtype=np.float32)
            pose_draw = []

        # 2. Check hands from Holistic
        lh_landmarks = results.left_hand_landmarks.landmark if results.left_hand_landmarks else None
        rh_landmarks = results.right_hand_landmarks.landmark if results.right_hand_landmarks else None

        # 3. Robust fallback: if Holistic did not find hands, use dedicated Hands detector!
        if lh_landmarks is None and rh_landmarks is None:
            hands_res = _hands_detector.process(image_rgb)
            if hands_res.multi_hand_landmarks and hands_res.multi_handedness:
                for idx, hand_lms in enumerate(hands_res.multi_hand_landmarks):
                    # Classification gives 'Left' or 'Right'
                    label = hands_res.multi_handedness[idx].classification[0].label
                    if label == "Left" and lh_landmarks is None:
                        lh_landmarks = hand_lms.landmark
                    elif label == "Right" and rh_landmarks is None:
                        rh_landmarks = hand_lms.landmark
                    elif rh_landmarks is None:
                        rh_landmarks = hand_lms.landmark
                    elif lh_landmarks is None:
                        lh_landmarks = hand_lms.landmark

        # Extract Left Hand (21 * 3 = 63)
        if lh_landmarks is not None:
            lh = np.array([[res.x, res.y, res.z] for res in lh_landmarks]).flatten()
            lh_draw = [[float(res.x), float(res.y)] for res in lh_landmarks]
        else:
            lh = np.zeros(63, dtype=np.float32)
            lh_draw = []

        # Extract Right Hand (21 * 3 = 63)
        if rh_landmarks is not None:
            rh = np.array([[res.x, res.y, res.z] for res in rh_landmarks]).flatten()
            rh_draw = [[float(res.x), float(res.y)] for res in rh_landmarks]
        else:
            rh = np.zeros(63, dtype=np.float32)
            rh_draw = []

        has_hands = (lh_landmarks is not None) or (rh_landmarks is not None)
        keypoints = np.concatenate([pose, lh, rh]).astype(np.float32)

        draw_data = {
            "pose": pose_draw,
            "left_hand": lh_draw,
            "right_hand": rh_draw
        }

        return keypoints, has_hands, draw_data


def close():
    """Release MediaPipe resources on shutdown."""
    with _mp_lock:
        _holistic.close()
        _hands_detector.close()
