"""
Shared feature extraction for Sign2Voice (Feature Set 3.0) + Feature Set 2.0 and legacy helpers.

Used identically by both offline training/evaluation (Parquet / webcam landmark files)
and real-time MediaPipe Holistic inference so there is zero train-serve skew.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

FEATURE_VERSION = "3.0"
SUPPORTED_FEATURE_VERSIONS: tuple[str, ...] = ("2.0", "3.0")

# Pose indices from MediaPipe Holistic (33 pose landmarks):
# 0: nose, 11: left_shoulder, 12: right_shoulder, 13: left_elbow, 14: right_elbow,
# 15: left_wrist, 16: right_wrist
POSE_INDICES: tuple[int, ...] = (0, 11, 12, 13, 14, 15, 16)
LEGACY_POSE_INDICES: tuple[int, ...] = (0, 11, 12, 13, 14)

NUM_POSE_PTS = len(POSE_INDICES)       # 7
NUM_HAND_PTS = 21
TOTAL_RAW_PTS = NUM_POSE_PTS + 2 * NUM_HAND_PTS  # 49

# Hand landmark constants
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIP_INDICES: tuple[int, ...] = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)

_FINGER_CHAINS: tuple[tuple[int, int, int], ...] = (
    (WRIST, THUMB_CMC, THUMB_MCP), (THUMB_CMC, THUMB_MCP, THUMB_IP), (THUMB_MCP, THUMB_IP, THUMB_TIP),
    (WRIST, INDEX_MCP, INDEX_PIP), (INDEX_MCP, INDEX_PIP, INDEX_DIP), (INDEX_PIP, INDEX_DIP, INDEX_TIP),
    (WRIST, MIDDLE_MCP, MIDDLE_PIP), (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP), (MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    (WRIST, RING_MCP, RING_PIP), (RING_MCP, RING_PIP, RING_DIP), (RING_PIP, RING_DIP, RING_TIP),
    (WRIST, PINKY_MCP, PINKY_PIP), (PINKY_MCP, PINKY_PIP, PINKY_DIP), (PINKY_PIP, PINKY_DIP, PINKY_TIP),
)

# v2 Feature dims (365 total): preserved for backward-compatible live serving of v2 models
STATIC_FEATURE_DIM_V2 = 206
VELOCITY_FEATURE_DIM_V2 = 159
TOTAL_FEATURE_DIM_V2 = STATIC_FEATURE_DIM_V2 + VELOCITY_FEATURE_DIM_V2  # 365

# v3 Feature dims (486 total):
#   Static (218): 21 (pose) + 63 (lh) + 63 (rh) + 12 (anchors) + 12 (inter-hand) + 22 (lh geom) + 22 (rh geom) + 3 (presence)
#   Order-1 Vel (214): 159 (pose/lh/rh/anchors) + 11 (inter-hand vel) + 44 (finger geom vel)
#   Wrist Kinematics (10): 2 (L/R wrist speed) + 6 (L/R unit dir) + 2 (L/R direction consistency)
#   Lag-2 Accel dx2 (44): 21 (pose) + 12 (anchors) + 11 (inter-hand)
STATIC_FEATURE_DIM = 218
VELOCITY_FEATURE_DIM = 268
TOTAL_FEATURE_DIM = STATIC_FEATURE_DIM + VELOCITY_FEATURE_DIM  # 486


def build_legacy_frame_vector(pose_15: np.ndarray, lh_63: np.ndarray, rh_63: np.ndarray) -> np.ndarray:
    """
    Build the 141-feature vector matching Colab Cell 13's Parquet flattening order:
    [left_hand (63), pose_5 (15), right_hand (63)].
    """
    return np.concatenate([
        np.asarray(lh_63, dtype=np.float32).reshape(63),
        np.asarray(pose_15, dtype=np.float32).reshape(15),
        np.asarray(rh_63, dtype=np.float32).reshape(63),
    ]).astype(np.float32)


def canonical_raw_frame(
    pose_pts: np.ndarray | None,
    lh_pts: np.ndarray | None,
    rh_pts: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pack (7, 3) pose, (21, 3) left hand, and (21, 3) right hand into a canonical
    (49, 3) landmark array and (3,) presence vector [has_pose, has_lh, has_rh].
    """
    lm = np.zeros((TOTAL_RAW_PTS, 3), dtype=np.float32)
    presence = np.zeros(3, dtype=np.float32)

    if pose_pts is not None and np.asarray(pose_pts).shape == (NUM_POSE_PTS, 3):
        arr = np.nan_to_num(np.asarray(pose_pts, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if np.any(arr != 0.0):
            lm[0:NUM_POSE_PTS] = arr
            presence[0] = 1.0

    if lh_pts is not None and np.asarray(lh_pts).shape == (NUM_HAND_PTS, 3):
        arr = np.nan_to_num(np.asarray(lh_pts, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if np.any(arr != 0.0):
            lm[NUM_POSE_PTS:NUM_POSE_PTS + NUM_HAND_PTS] = arr
            presence[1] = 1.0

    if rh_pts is not None and np.asarray(rh_pts).shape == (NUM_HAND_PTS, 3):
        arr = np.nan_to_num(np.asarray(rh_pts, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if np.any(arr != 0.0):
            lm[NUM_POSE_PTS + NUM_HAND_PTS:TOTAL_RAW_PTS] = arr
            presence[2] = 1.0

    return lm, presence


def raw_sequence_from_parquet_df(df) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a Kaggle/InHouse Holistic Parquet DataFrame (columns: frame, type,
    landmark_index, x, y, z) into (T, 49, 3) raw landmarks and (T, 3) presence flags.
    """
    pose_lookup = {lm_idx: pos for pos, lm_idx in enumerate(POSE_INDICES)}
    relevant = df[
        (df["type"].isin(["left_hand", "right_hand"]))
        | ((df["type"] == "pose") & (df["landmark_index"].isin(POSE_INDICES)))
    ]

    frames_sorted = sorted(df["frame"].unique())
    t_len = len(frames_sorted)
    if t_len == 0:
        return np.zeros((0, TOTAL_RAW_PTS, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    frame_to_idx = {f: i for i, f in enumerate(frames_sorted)}
    seq = np.zeros((t_len, TOTAL_RAW_PTS, 3), dtype=np.float32)
    presence = np.zeros((t_len, 3), dtype=np.float32)

    for row in relevant.itertuples(index=False):
        t_idx = frame_to_idx.get(row.frame)
        if t_idx is None:
            continue
        x = 0.0 if np.isnan(row.x) else float(row.x)
        y = 0.0 if np.isnan(row.y) else float(row.y)
        z = 0.0 if np.isnan(row.z) else float(row.z)
        if x == 0.0 and y == 0.0 and z == 0.0:
            continue

        if row.type == "pose":
            slot = pose_lookup.get(int(row.landmark_index))
            if slot is not None:
                seq[t_idx, slot] = (x, y, z)
                presence[t_idx, 0] = 1.0
        elif row.type == "left_hand" and 0 <= int(row.landmark_index) < NUM_HAND_PTS:
            seq[t_idx, NUM_POSE_PTS + int(row.landmark_index)] = (x, y, z)
            presence[t_idx, 1] = 1.0
        elif row.type == "right_hand" and 0 <= int(row.landmark_index) < NUM_HAND_PTS:
            seq[t_idx, NUM_POSE_PTS + NUM_HAND_PTS + int(row.landmark_index)] = (x, y, z)
            presence[t_idx, 2] = 1.0

    return seq, presence


def resample_sequence(
    raw_seq: np.ndarray,
    presence: np.ndarray,
    target_len: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Uniformly resample a (N, 49, 3) landmark sequence and (N, 3) presence flags to
    (target_len, 49, 3) and (target_len, 3) using linear interpolation on valid frames.
    """
    raw = np.asarray(raw_seq, dtype=np.float32)
    pres = np.asarray(presence, dtype=np.float32)
    n = len(raw)
    if n == 0:
        return np.zeros((target_len, TOTAL_RAW_PTS, 3), dtype=np.float32), np.zeros((target_len, 3), dtype=np.float32)
    if n == 1:
        return np.repeat(raw, target_len, axis=0), np.repeat(pres, target_len, axis=0)
    if n == target_len:
        return raw.copy(), pres.copy()

    src_t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    dst_t = np.linspace(0.0, 1.0, target_len, dtype=np.float32)

    out_seq = np.zeros((target_len, TOTAL_RAW_PTS, 3), dtype=np.float32)
    out_pres = np.zeros((target_len, 3), dtype=np.float32)

    # Interpolate each anatomical group only across frames where that group was detected
    group_slices = [
        (0, slice(0, NUM_POSE_PTS)),
        (1, slice(NUM_POSE_PTS, NUM_POSE_PTS + NUM_HAND_PTS)),
        (2, slice(NUM_POSE_PTS + NUM_HAND_PTS, TOTAL_RAW_PTS)),
    ]

    for g_idx, g_slice in group_slices:
        valid = pres[:, g_idx] > 0.5
        if not np.any(valid):
            continue
        # Nearest presence mask so missing segments do not falsely interpolate across huge gaps
        nearest_idx = np.clip(np.round(dst_t * (n - 1)).astype(int), 0, n - 1)
        out_pres[:, g_idx] = (pres[nearest_idx, g_idx] > 0.5).astype(np.float32)

        valid_t = src_t[valid]
        valid_vals = raw[valid, g_slice, :]
        active_dst = out_pres[:, g_idx] > 0.5
        if not np.any(active_dst):
            continue
        for pt in range(valid_vals.shape[1]):
            for coord in range(3):
                out_seq[active_dst, g_slice.start + pt, coord] = np.interp(
                    dst_t[active_dst], valid_t, valid_vals[:, pt, coord]
                )

    return out_seq, out_pres


def _normalize_hand_and_geom(
    hand: np.ndarray,
    present: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Center hand on wrist (0), scale by palm size (wrist -> middle MCP), and compute
    22 geometric features: 15 finger bend angles + 5 tip-to-wrist dists + 2 roll (sin, cos).
    """
    t_len = hand.shape[0]
    centred = hand - hand[:, WRIST:WRIST + 1, :]

    palm_scale = np.linalg.norm(centred[:, MIDDLE_MCP, :2], axis=1)
    fallback_scale = np.max(np.linalg.norm(centred[:, :, :2], axis=2), axis=1)
    scale = np.where(palm_scale > 1e-4, palm_scale, fallback_scale)
    scale = np.where(scale > 1e-4, scale, 1.0)

    norm_hand = centred / scale[:, None, None]
    mask = (present > 0.5).astype(np.float32)
    norm_hand *= mask[:, None, None]

    # 15 joint bend angles in 3D
    bends = []
    for a, b, c in _FINGER_CHAINS:
        v1 = norm_hand[:, a, :] - norm_hand[:, b, :]
        v2 = norm_hand[:, c, :] - norm_hand[:, b, :]
        denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-7
        cos = np.clip((v1 * v2).sum(axis=1) / denom, -1.0, 1.0)
        bends.append(np.arccos(cos) * mask)

    # 5 fingertip-to-wrist distances
    tip_dists = [np.linalg.norm(norm_hand[:, tip, :], axis=1) * mask for tip in FINGERTIP_INDICES]

    # Hand roll (angle rotating wrist->middle_MCP upright)
    axis = norm_hand[:, MIDDLE_MCP, :2]
    roll = np.arctan2(axis[:, 0], -axis[:, 1])
    roll_feats = [np.sin(roll) * mask, np.cos(roll) * mask]

    geom = np.stack(bends + tip_dists + roll_feats, axis=1).astype(np.float32)
    return norm_hand, geom


def _safe_diff(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """First-order temporal difference masked across missing-frame transitions."""
    diff = np.zeros_like(arr)
    pair_valid = (valid_mask[1:] * valid_mask[:-1])[:, None]
    diff[1:] = (arr[1:] - arr[:-1]) * pair_valid
    return diff


def _safe_diff_lag2(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Second-order lag-2 difference (t - (t-2)) masked when any of {t-2, t-1, t} dropped."""
    diff = np.zeros_like(arr)
    if len(arr) > 2:
        triple_valid = (valid_mask[2:] * valid_mask[1:-1] * valid_mask[:-2])[:, None]
        diff[2:] = (arr[2:] - arr[:-2]) * triple_valid
    return diff


def _wrist_kinematics(vel_wrist: np.ndarray, pair_valid: np.ndarray) -> np.ndarray:
    """Compute speed magnitude (1), unit motion direction (3), and cosine turnaround (1)."""
    t_len = len(vel_wrist)
    speed = np.linalg.norm(vel_wrist, axis=1, keepdims=True) * pair_valid[:, None]
    moving = (speed[:, 0] > 1e-4) & (pair_valid > 0.5)

    unit_dir = np.zeros_like(vel_wrist)
    unit_dir[moving] = vel_wrist[moving] / speed[moving]

    consistency = np.zeros((t_len, 1), dtype=np.float32)
    if t_len > 1:
        both_moving = moving[1:] & moving[:-1]
        dots = np.sum(unit_dir[1:] * unit_dir[:-1], axis=1)
        consistency[1:, 0] = np.where(both_moving, np.clip(dots, -1.0, 1.0), 0.0)

    return np.concatenate([speed, unit_dir, consistency], axis=1).astype(np.float32)


def _compute_inter_hand_features(
    pose: np.ndarray,
    lh: np.ndarray,
    rh: np.ndarray,
    pose_mask: np.ndarray,
    lh_mask: np.ndarray,
    rh_mask: np.ndarray,
    sh_width: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute 12 body-scale-normalized inter-hand interaction features:
      - 3D offset between R and L wrists (3)
      - Euclidean wrist-to-wrist distance (1)
      - Closest fingertip of each hand to opposite palm center (2)
      - 5 matching fingertip-to-fingertip distances (5)
      - Both-hands visibility flag (1)
    """
    both_mask = (lh_mask * rh_mask).astype(np.float32)
    lh_palm = np.linalg.norm(lh[:, MIDDLE_MCP, :2] - lh[:, WRIST, :2], axis=1)
    rh_palm = np.linalg.norm(rh[:, MIDDLE_MCP, :2] - rh[:, WRIST, :2], axis=1)
    avg_palm = 0.5 * (lh_palm + rh_palm)
    fallback_scale = np.where(avg_palm > 1e-4, avg_palm, 1.0)
    scale_body = np.where((pose_mask > 0.5) & (sh_width > 1e-4), sh_width, fallback_scale)

    wrist_vec = ((rh[:, WRIST, :] - lh[:, WRIST, :]) / scale_body[:, None]) * both_mask[:, None]
    wrist_dist = (np.linalg.norm(wrist_vec, axis=1, keepdims=True)) * both_mask[:, None]

    # Closest fingertip on each hand to the opposite palm center (MIDDLE_MCP)
    lh_tips = lh[:, FINGERTIP_INDICES, :]
    rh_tips = rh[:, FINGERTIP_INDICES, :]
    lh_tip_to_rh_palm = (
        np.min(np.linalg.norm(lh_tips - rh[:, MIDDLE_MCP:MIDDLE_MCP + 1, :], axis=2), axis=1, keepdims=True)
        / scale_body[:, None]
    ) * both_mask[:, None]
    rh_tip_to_lh_palm = (
        np.min(np.linalg.norm(rh_tips - lh[:, MIDDLE_MCP:MIDDLE_MCP + 1, :], axis=2), axis=1, keepdims=True)
        / scale_body[:, None]
    ) * both_mask[:, None]

    # Matching fingertip-to-fingertip distances (thumb..pinky)
    pair_tip_dists = (
        np.linalg.norm(lh_tips - rh_tips, axis=2) / scale_body[:, None]
    ) * both_mask[:, None]

    inter = np.concatenate(
        [wrist_vec, wrist_dist, lh_tip_to_rh_palm, rh_tip_to_lh_palm, pair_tip_dists, both_mask[:, None]],
        axis=1,
    ).astype(np.float32)
    return inter, both_mask


def extract_sequence_features(
    raw_seq: np.ndarray,
    presence: np.ndarray,
    seq_len: int = 40,
    feature_version: str = FEATURE_VERSION,
) -> np.ndarray:
    """
    Convert a raw (N, 49, 3) landmark sequence + (N, 3) presence flags into a
    normalized, motion-augmented float32 sequence:
      - feature_version == "2.0" -> (seq_len, 365)
      - feature_version == "3.0" -> (seq_len, 486)
    """
    if feature_version not in SUPPORTED_FEATURE_VERSIONS:
        raise ValueError(f"Unsupported feature_version '{feature_version}'")

    seq_r, pres_r = resample_sequence(raw_seq, presence, target_len=seq_len)
    pose = seq_r[:, 0:NUM_POSE_PTS, :]
    lh = seq_r[:, NUM_POSE_PTS:NUM_POSE_PTS + NUM_HAND_PTS, :]
    rh = seq_r[:, NUM_POSE_PTS + NUM_HAND_PTS:TOTAL_RAW_PTS, :]

    pose_mask = (pres_r[:, 0] > 0.5).astype(np.float32)
    lh_mask = (pres_r[:, 1] > 0.5).astype(np.float32)
    rh_mask = (pres_r[:, 2] > 0.5).astype(np.float32)

    # Pose normalization: shoulder midpoint + XY shoulder width
    l_sh = pose[:, 1, :]
    r_sh = pose[:, 2, :]
    sh_mid = 0.5 * (l_sh + r_sh)
    sh_width = np.linalg.norm(l_sh[:, :2] - r_sh[:, :2], axis=1)
    sh_width = np.where(sh_width > 1e-4, sh_width, 1.0)

    pose_norm = ((pose - sh_mid[:, None, :]) / sh_width[:, None, None]) * pose_mask[:, None, None]

    # Hand normalization + geometric invariants
    lh_norm, lh_geom = _normalize_hand_and_geom(lh, lh_mask)
    rh_norm, rh_geom = _normalize_hand_and_geom(rh, rh_mask)

    # Hand-to-body anchors (12 dims): wrists relative to shoulder midpoint and nose
    nose = pose[:, 0, :]
    lh_body_mask = (pose_mask * lh_mask)[:, None]
    rh_body_mask = (pose_mask * rh_mask)[:, None]

    lh_from_sh = ((lh[:, WRIST, :] - sh_mid) / sh_width[:, None]) * lh_body_mask
    lh_from_nose = ((lh[:, WRIST, :] - nose) / sh_width[:, None]) * lh_body_mask
    rh_from_sh = ((rh[:, WRIST, :] - sh_mid) / sh_width[:, None]) * rh_body_mask
    rh_from_nose = ((rh[:, WRIST, :] - nose) / sh_width[:, None]) * rh_body_mask

    anchors = np.concatenate([lh_from_sh, lh_from_nose, rh_from_sh, rh_from_nose], axis=1)

    pose_flat = pose_norm.reshape(seq_len, -1)
    lh_flat = lh_norm.reshape(seq_len, -1)
    rh_flat = rh_norm.reshape(seq_len, -1)

    vel_pose = _safe_diff(pose_flat, pose_mask)
    vel_lh = _safe_diff(lh_flat, lh_mask)
    vel_rh = _safe_diff(rh_flat, rh_mask)
    vel_lh_sh = _safe_diff(lh_from_sh, pose_mask * lh_mask)
    vel_lh_nose = _safe_diff(lh_from_nose, pose_mask * lh_mask)
    vel_rh_sh = _safe_diff(rh_from_sh, pose_mask * rh_mask)
    vel_rh_nose = _safe_diff(rh_from_nose, pose_mask * rh_mask)

    vel_base = np.concatenate([
        vel_pose, vel_lh, vel_rh, vel_lh_sh, vel_lh_nose, vel_rh_sh, vel_rh_nose,
    ], axis=1)

    if feature_version == "2.0":
        out = np.concatenate([
            pose_flat, lh_flat, rh_flat, anchors, lh_geom, rh_geom, pres_r, vel_base
        ], axis=1).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    # Feature Set 3.0 extensions:
    inter_hand, both_mask = _compute_inter_hand_features(
        pose, lh, rh, pose_mask, lh_mask, rh_mask, sh_width
    )
    vel_inter = _safe_diff(inter_hand[:, :11], both_mask)
    vel_lh_geom = _safe_diff(lh_geom, lh_mask)
    vel_rh_geom = _safe_diff(rh_geom, rh_mask)

    lh_pair_valid = np.zeros(seq_len, dtype=np.float32)
    rh_pair_valid = np.zeros(seq_len, dtype=np.float32)
    if seq_len > 1:
        m_lh = pose_mask * lh_mask
        m_rh = pose_mask * rh_mask
        lh_pair_valid[1:] = m_lh[1:] * m_lh[:-1]
        rh_pair_valid[1:] = m_rh[1:] * m_rh[:-1]

    lh_kin = _wrist_kinematics(vel_lh_sh, lh_pair_valid)
    rh_kin = _wrist_kinematics(vel_rh_sh, rh_pair_valid)

    accel_pose = _safe_diff_lag2(pose_flat, pose_mask)
    accel_anchors = np.concatenate([
        _safe_diff_lag2(lh_from_sh, pose_mask * lh_mask),
        _safe_diff_lag2(lh_from_nose, pose_mask * lh_mask),
        _safe_diff_lag2(rh_from_sh, pose_mask * rh_mask),
        _safe_diff_lag2(rh_from_nose, pose_mask * rh_mask),
    ], axis=1)
    accel_inter = _safe_diff_lag2(inter_hand[:, :11], both_mask)

    out = np.concatenate([
        pose_flat, lh_flat, rh_flat, anchors, inter_hand, lh_geom, rh_geom, pres_r,
        vel_base, vel_inter, vel_lh_geom, vel_rh_geom,
        lh_kin, rh_kin,
        accel_pose, accel_anchors, accel_inter,
    ], axis=1).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
