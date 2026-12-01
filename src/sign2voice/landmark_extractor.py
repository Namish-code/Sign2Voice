"""
Session-isolated MediaPipe Holistic landmark extraction for Sign2Voice.

Each client session owns its own HolisticTracker instance so stateful tracking
never leaks across concurrent clients.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

import cv2
import mediapipe.python.solutions.holistic as mp_holistic
import numpy as np

from src.sign2voice.features import (
    LEGACY_POSE_INDICES,
    NUM_HAND_PTS,
    POSE_INDICES,
    build_legacy_frame_vector,
    canonical_raw_frame,
)


@dataclass
class FrameLandmarks:
    raw_49x3: np.ndarray        # (49, 3) canonical landmarks for v2 feature pipeline
    presence_3: np.ndarray      # (3,) [has_pose, has_lh, has_rh]
    legacy_141: np.ndarray      # (141,) [lh, pose, rh] matching legacy model order
    has_hands: bool
    draw_data: dict[str, Any]   # normalized 2D points for skeleton overlay


def decode_base64_frame(base64_str: str) -> np.ndarray | None:
    """Decode base64 JPEG data URL (or raw base64 string) into an OpenCV BGR frame."""
    try:
        if not base64_str:
            return None
        if "," in base64_str:
            base64_str = base64_str.split(",", 1)[1]
        img_bytes = base64.b64decode(base64_str)
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def decode_binary_frame(raw_bytes: bytes) -> np.ndarray | None:
    """Decode raw JPEG bytes into an OpenCV BGR frame."""
    try:
        if not raw_bytes:
            return None
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


class HolisticTracker:
    """Per-session MediaPipe Holistic extractor."""

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.4,
        min_tracking_confidence: float = 0.4,
    ):
        self._holistic = mp_holistic.Holistic(
            model_complexity=int(model_complexity),
            min_detection_confidence=float(min_detection_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )

    def extract(self, frame_bgr: np.ndarray) -> FrameLandmarks:
        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._holistic.process(image_rgb)

        # 1. Pose landmarks
        if results.pose_landmarks:
            lms = results.pose_landmarks.landmark
            pose_v2 = np.array(
                [[lms[i].x, lms[i].y, lms[i].z] for i in POSE_INDICES], dtype=np.float32
            )
            pose_legacy = np.array(
                [[lms[i].x, lms[i].y, lms[i].z] for i in LEGACY_POSE_INDICES], dtype=np.float32
            ).flatten()
            # Frontend draws first 5 pose points: nose, L/R shoulders, L/R elbows
            pose_draw = [[float(lms[i].x), float(lms[i].y)] for i in LEGACY_POSE_INDICES]
        else:
            pose_v2 = None
            pose_legacy = np.zeros(len(LEGACY_POSE_INDICES) * 3, dtype=np.float32)
            pose_draw = []

        # 2. Left & Right Hands (MediaPipe Holistic assigns anatomical handedness consistently)
        if results.left_hand_landmarks:
            lh_lms = results.left_hand_landmarks.landmark
            lh_pts = np.array([[p.x, p.y, p.z] for p in lh_lms], dtype=np.float32)
            lh_draw = [[float(p.x), float(p.y)] for p in lh_lms]
        else:
            lh_pts = None
            lh_draw = []

        if results.right_hand_landmarks:
            rh_lms = results.right_hand_landmarks.landmark
            rh_pts = np.array([[p.x, p.y, p.z] for p in rh_lms], dtype=np.float32)
            rh_draw = [[float(p.x), float(p.y)] for p in rh_lms]
        else:
            rh_pts = None
            rh_draw = []

        raw_49x3, presence_3 = canonical_raw_frame(pose_v2, lh_pts, rh_pts)
        lh_flat = lh_pts.flatten() if lh_pts is not None else np.zeros(NUM_HAND_PTS * 3, dtype=np.float32)
        rh_flat = rh_pts.flatten() if rh_pts is not None else np.zeros(NUM_HAND_PTS * 3, dtype=np.float32)
        legacy_141 = build_legacy_frame_vector(pose_legacy, lh_flat, rh_flat)

        has_hands = bool(presence_3[1] > 0.5 or presence_3[2] > 0.5)
        draw_data = {
            "pose": pose_draw,
            "left_hand": lh_draw,
            "right_hand": rh_draw,
        }

        return FrameLandmarks(
            raw_49x3=raw_49x3,
            presence_3=presence_3,
            legacy_141=legacy_141,
            has_hands=has_hands,
            draw_data=draw_data,
        )

    def close(self) -> None:
        self._holistic.close()
