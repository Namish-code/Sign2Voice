"""
Spatial and temporal sequence augmentation for raw (T, 49, 3) landmark sequences.
Applied ONLY to the training split before feature extraction.
"""

from __future__ import annotations

import numpy as np

from src.sign2voice.features import (
    NUM_HAND_PTS,
    NUM_POSE_PTS,
    TOTAL_RAW_PTS,
    resample_sequence,
)


def _mirror_sequence(raw_seq: np.ndarray, presence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Horizontally mirror a (T, 49, 3) sequence:
    - Flip x -> 1.0 - x (on present points)
    - Swap left/right pose pairs: (1<->2 shoulders, 3<->4 elbows, 5<->6 wrists)
    - Swap left_hand <-> right_hand landmarks and presence flags
    """
    seq = raw_seq.copy()
    pres = presence.copy()

    # Mirror x in image coordinates [0, 1] only where group is present
    pose_mask = pres[:, 0] > 0.5
    lh_mask = pres[:, 1] > 0.5
    rh_mask = pres[:, 2] > 0.5

    seq[pose_mask, 0:NUM_POSE_PTS, 0] = 1.0 - seq[pose_mask, 0:NUM_POSE_PTS, 0]
    seq[lh_mask, NUM_POSE_PTS:NUM_POSE_PTS + NUM_HAND_PTS, 0] = (
        1.0 - seq[lh_mask, NUM_POSE_PTS:NUM_POSE_PTS + NUM_HAND_PTS, 0]
    )
    seq[rh_mask, NUM_POSE_PTS + NUM_HAND_PTS:TOTAL_RAW_PTS, 0] = (
        1.0 - seq[rh_mask, NUM_POSE_PTS + NUM_HAND_PTS:TOTAL_RAW_PTS, 0]
    )

    # Swap left <-> right pose slots
    for a, b in ((1, 2), (3, 4), (5, 6)):
        seq[:, [a, b], :] = seq[:, [b, a], :]

    # Swap left_hand <-> right_hand
    lh_slice = slice(NUM_POSE_PTS, NUM_POSE_PTS + NUM_HAND_PTS)
    rh_slice = slice(NUM_POSE_PTS + NUM_HAND_PTS, TOTAL_RAW_PTS)
    lh_copy = seq[:, lh_slice, :].copy()
    seq[:, lh_slice, :] = seq[:, rh_slice, :]
    seq[:, rh_slice, :] = lh_copy
    pres[:, [1, 2]] = pres[:, [2, 1]]

    return seq, pres


def augment_sequence(
    raw_seq: np.ndarray,
    presence: np.ndarray,
    rng: np.random.Generator,
    mirror_prob: float = 0.5,
    rotation_deg: float = 18.0,
    scale_range: tuple[float, float] = (0.85, 1.15),
    noise_std: float = 0.006,
    speed_range: tuple[float, float] = (0.75, 1.30),
    hand_drop_prob: float = 0.20,
    active_crop_prob: float = 0.45,
    resting_hand_drop_prob: float = 0.35,
    temporal_mask_prob: float = 0.40,
    temporal_mask_range: tuple[float, float] = (0.15, 0.28),
    spatial_occlusion_prob: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply realistic spatial and temporal augmentations to a raw landmark sequence."""
    seq = np.asarray(raw_seq, dtype=np.float32).copy()
    pres = np.asarray(presence, dtype=np.float32).copy()
    n = len(seq)
    if n == 0:
        return seq, pres

    # 1. Temporal crop (strips idle lead-in/lead-out in active_crop_prob cases) + speed jitter
    if n >= 16:
        if n >= 24 and rng.random() < active_crop_prob:
            trim_start = int(rng.uniform(0.10, 0.26) * n)
            trim_end = n - int(rng.uniform(0.10, 0.26) * n)
        else:
            trim_start = int(rng.integers(0, max(1, int(0.08 * n))))
            trim_end = n - int(rng.integers(0, max(1, int(0.08 * n))))
        if trim_end - trim_start >= 10:
            seq = seq[trim_start:trim_end]
            pres = pres[trim_start:trim_end]
        speed = float(rng.uniform(*speed_range))
        new_len = max(10, int(round(len(seq) / speed)))
        seq, pres = resample_sequence(seq, pres, target_len=new_len)

    # 2. Horizontal mirror (left <-> right hand swap)
    if rng.random() < mirror_prob:
        seq, pres = _mirror_sequence(seq, pres)

    # 2b. Simulate close-up laptop framing by dropping the lower/resting hand when both are visible
    has_lh = bool(np.any(pres[:, 1] > 0.5))
    has_rh = bool(np.any(pres[:, 2] > 0.5))
    if has_lh and has_rh and rng.random() < resting_hand_drop_prob:
        lh_y = float(np.mean(seq[pres[:, 1] > 0.5, NUM_POSE_PTS, 1]))
        rh_y = float(np.mean(seq[pres[:, 2] > 0.5, NUM_POSE_PTS + NUM_HAND_PTS, 1]))
        # Drop whichever hand sits noticeably lower in frame (resting hand off-screen)
        if lh_y > rh_y + 0.04:
            seq[:, NUM_POSE_PTS:NUM_POSE_PTS + NUM_HAND_PTS, :] = 0.0
            pres[:, 1] = 0.0
        elif rh_y > lh_y + 0.04:
            seq[:, NUM_POSE_PTS + NUM_HAND_PTS:TOTAL_RAW_PTS, :] = 0.0
            pres[:, 2] = 0.0

    # 3. Slight in-plane rotation & scale jitter around frame center (0.5, 0.5)
    angle = np.deg2rad(float(rng.uniform(-rotation_deg, rotation_deg)))
    scale = float(rng.uniform(*scale_range))
    cos_a, sin_a = np.cos(angle) * scale, np.sin(angle) * scale

    dx = seq[:, :, 0] - 0.5
    dy = seq[:, :, 1] - 0.5
    rx = 0.5 + (cos_a * dx - sin_a * dy)
    ry = 0.5 + (sin_a * dx + cos_a * dy)
    seq[:, :, 0] = rx
    seq[:, :, 1] = ry

    # 4. Per-joint tremor / MediaPipe jitter
    if noise_std > 0:
        seq += rng.normal(0.0, noise_std, size=seq.shape).astype(np.float32)

    # 5. Occasional brief single-hand dropout (simulates MediaPipe tracking blip)
    if rng.random() < hand_drop_prob and len(seq) >= 12:
        max_drop = max(2, min(6, len(seq) // 4))
        drop_len = int(rng.integers(1, max_drop + 1))
        start = int(rng.integers(0, len(seq) - drop_len + 1))
        if rng.random() < 0.5:
            seq[start:start + drop_len, NUM_POSE_PTS:NUM_POSE_PTS + NUM_HAND_PTS, :] = 0.0
            pres[start:start + drop_len, 1] = 0.0
        else:
            seq[start:start + drop_len, NUM_POSE_PTS + NUM_HAND_PTS:TOTAL_RAW_PTS, :] = 0.0
            pres[start:start + drop_len, 2] = 0.0

    # 6. hoyso48-style contiguous temporal occlusion masking (zeros frames + presence safely)
    if rng.random() < temporal_mask_prob and len(seq) >= 14:
        frac = float(rng.uniform(*temporal_mask_range))
        mask_len = max(2, min(len(seq) - 8, int(round(len(seq) * frac))))
        if mask_len >= 2:
            m_start = int(rng.integers(0, len(seq) - mask_len + 1))
            seq[m_start:m_start + mask_len] = 0.0
            pres[m_start:m_start + mask_len] = 0.0

    # 7. Spatial finger occlusion simulation (freeze subset of finger joints over a slice)
    if rng.random() < spatial_occlusion_prob and len(seq) >= 12:
        span_len = max(3, int(round(len(seq) * float(rng.uniform(0.25, 0.50)))))
        span_len = min(span_len, len(seq) - 1)
        s_start = int(rng.integers(1, len(seq) - span_len + 1))
        for g_idx, hand_start in ((1, NUM_POSE_PTS), (2, NUM_POSE_PTS + NUM_HAND_PTS)):
            if pres[s_start - 1, g_idx] > 0.5:
                n_occ = int(rng.integers(3, 8))
                occ_offsets = rng.choice(np.arange(1, NUM_HAND_PTS), size=n_occ, replace=False)
                occ_idx = hand_start + occ_offsets
                seq[s_start:s_start + span_len, occ_idx, :] = seq[s_start - 1:s_start, occ_idx, :]

    # Enforce zeroed coordinates wherever presence == 0
    for g_idx, g_slice in (
        (0, slice(0, NUM_POSE_PTS)),
        (1, slice(NUM_POSE_PTS, NUM_POSE_PTS + NUM_HAND_PTS)),
        (2, slice(NUM_POSE_PTS + NUM_HAND_PTS, TOTAL_RAW_PTS)),
    ):
        absent = pres[:, g_idx] < 0.5
        seq[absent, g_slice, :] = 0.0

    return seq, pres
