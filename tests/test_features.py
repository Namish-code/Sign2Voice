import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sign2voice.augmentation import augment_sequence
from src.sign2voice.features import (
    NUM_HAND_PTS,
    NUM_POSE_PTS,
    STATIC_FEATURE_DIM,
    TOTAL_FEATURE_DIM,
    TOTAL_FEATURE_DIM_V2,
    TOTAL_RAW_PTS,
    build_legacy_frame_vector,
    canonical_raw_frame,
    extract_sequence_features,
    resample_sequence,
)


def _sample_frame(shift=(0.0, 0.0, 0.0), scale=1.0):
    pose = np.array([
        [0.50, 0.25, 0.0],   # nose
        [0.40, 0.45, 0.0],   # left shoulder
        [0.60, 0.45, 0.0],   # right shoulder
        [0.35, 0.65, 0.0],   # left elbow
        [0.65, 0.65, 0.0],   # right elbow
        [0.35, 0.50, -0.1],  # left wrist
        [0.65, 0.50, -0.1],  # right wrist
    ], dtype=np.float32) * scale + np.array(shift, dtype=np.float32)

    t = np.linspace(0.0, 1.0, NUM_HAND_PTS, dtype=np.float32)
    lh = np.stack([
        0.35 + 0.04 * np.sin(t * 3.0),
        0.50 - 0.08 * t,
        -0.02 * t,
    ], axis=1).astype(np.float32) * scale + np.array(shift, dtype=np.float32)
    # Ensure middle_MCP (idx 9) is distinctly non-zero relative to wrist (idx 0)
    lh[0] = np.array([0.35, 0.50, 0.0], dtype=np.float32) * scale + np.array(shift, dtype=np.float32)
    lh[9] = np.array([0.35, 0.44, 0.0], dtype=np.float32) * scale + np.array(shift, dtype=np.float32)

    rh = np.stack([
        0.65 + 0.04 * np.cos(t * 3.0),
        0.50 - 0.08 * t,
        -0.02 * t,
    ], axis=1).astype(np.float32) * scale + np.array(shift, dtype=np.float32)
    rh[0] = np.array([0.65, 0.50, 0.0], dtype=np.float32) * scale + np.array(shift, dtype=np.float32)
    rh[9] = np.array([0.65, 0.44, 0.0], dtype=np.float32) * scale + np.array(shift, dtype=np.float32)

    return canonical_raw_frame(pose, lh, rh)


class TestFeatures(unittest.TestCase):
    def test_output_shape_and_zero_safety(self):
        seq = np.zeros((15, TOTAL_RAW_PTS, 3), dtype=np.float32)
        pres = np.zeros((15, 3), dtype=np.float32)
        feats = extract_sequence_features(seq, pres, seq_len=40)
        self.assertEqual(feats.shape, (40, TOTAL_FEATURE_DIM))
        self.assertEqual(feats.dtype, np.float32)
        self.assertFalse(np.isnan(feats).any())
        self.assertTrue(np.allclose(feats, 0.0))

    def test_translation_and_scale_invariance(self):
        lm1, pr1 = _sample_frame(shift=(0.0, 0.0, 0.0), scale=1.0)
        lm2, pr2 = _sample_frame(shift=(0.15, -0.08, 0.05), scale=1.6)

        seq1 = np.repeat(lm1[None], 25, axis=0)
        pres1 = np.repeat(pr1[None], 25, axis=0)
        seq2 = np.repeat(lm2[None], 25, axis=0)
        pres2 = np.repeat(pr2[None], 25, axis=0)

        f1 = extract_sequence_features(seq1, pres1, seq_len=40)
        f2 = extract_sequence_features(seq2, pres2, seq_len=40)
        self.assertTrue(np.allclose(f1, f2, atol=1e-4))

    def test_velocity_dropout_guard(self):
        lm, pr = _sample_frame()
        seq = np.repeat(lm[None], 40, axis=0)
        pres = np.repeat(pr[None], 40, axis=0)
        # Drop left hand for first 20 frames
        seq[:20, NUM_POSE_PTS:NUM_POSE_PTS + NUM_HAND_PTS, :] = 0.0
        pres[:20, 1] = 0.0

        feats = extract_sequence_features(seq, pres, seq_len=40)
        # Left hand velocity slice starts at STATIC_FEATURE_DIM (218) + pose_vel (21)
        lh_vel_start = STATIC_FEATURE_DIM + 21
        lh_vel_at_reappear = feats[20, lh_vel_start:lh_vel_start + 63]
        self.assertTrue(np.allclose(lh_vel_at_reappear, 0.0))

    def test_v2_compatibility_and_moving_invariance(self):
        # Verify v2 mode stays at 365 dims for existing trained models
        lm, pr = _sample_frame()
        f_v2 = extract_sequence_features(
            np.repeat(lm[None], 15, axis=0),
            np.repeat(pr[None], 15, axis=0),
            seq_len=40,
            feature_version="2.0",
        )
        self.assertEqual(f_v2.shape, (40, TOTAL_FEATURE_DIM_V2))

        # Moving sequence shifted & scaled must yield identical Feature Set 3.0 (486 dims)
        seq1, pr1, seq2, pr2 = [], [], [], []
        for t_idx in range(20):
            dx = 0.008 * t_idx
            l1, p1 = _sample_frame(shift=(dx, -0.5 * dx, 0.0), scale=1.0)
            l2, p2 = _sample_frame(shift=(0.12 + dx * 1.5, -0.05 - 0.5 * dx * 1.5, 0.03), scale=1.5)
            seq1.append(l1)
            pr1.append(p1)
            seq2.append(l2)
            pr2.append(p2)

        f1 = extract_sequence_features(np.stack(seq1), np.stack(pr1), seq_len=40)
        f2 = extract_sequence_features(np.stack(seq2), np.stack(pr2), seq_len=40)
        self.assertEqual(f1.shape, (40, TOTAL_FEATURE_DIM))
        self.assertTrue(np.allclose(f1, f2, atol=1e-4))

    def test_occlusion_augmentations_keep_clean_outputs(self):
        lm, pr = _sample_frame()
        seq = np.repeat(lm[None], 30, axis=0)
        pres = np.repeat(pr[None], 30, axis=0)
        rng = np.random.default_rng(19)
        aug_seq, aug_pres = augment_sequence(
            seq,
            pres,
            rng=rng,
            temporal_mask_prob=1.0,
            spatial_occlusion_prob=1.0,
            hand_drop_prob=0.0,
            resting_hand_drop_prob=0.0,
        )
        self.assertFalse(np.isnan(aug_seq).any())
        self.assertTrue(np.any(np.sum(aug_pres, axis=1) == 0.0))
        feats = extract_sequence_features(aug_seq, aug_pres, seq_len=40)
        self.assertEqual(feats.shape, (40, TOTAL_FEATURE_DIM))
        self.assertFalse(np.isnan(feats).any())

    def test_legacy_vector_order_lh_pose_rh(self):
        pose = np.full(15, 2.0, dtype=np.float32)
        lh = np.full(63, 1.0, dtype=np.float32)
        rh = np.full(63, 3.0, dtype=np.float32)
        vec = build_legacy_frame_vector(pose, lh, rh)
        self.assertEqual(vec.shape, (141,))
        self.assertTrue(np.all(vec[:63] == 1.0))
        self.assertTrue(np.all(vec[63:78] == 2.0))
        self.assertTrue(np.all(vec[78:] == 3.0))

    def test_augmentation_preserves_absence_and_swaps_hands_on_mirror(self):
        lm, pr = _sample_frame()
        seq = np.repeat(lm[None], 30, axis=0)
        pres = np.repeat(pr[None], 30, axis=0)
        # Remove right hand completely
        seq[:, NUM_POSE_PTS + NUM_HAND_PTS:, :] = 0.0
        pres[:, 2] = 0.0

        rng = np.random.default_rng(7)
        aug_seq, aug_pres = augment_sequence(
            seq, pres, rng=rng, mirror_prob=1.0, rotation_deg=0.0, scale_range=(1.0, 1.0),
            noise_std=0.0, hand_drop_prob=0.0,
        )
        # After mirroring, original left hand moves to right hand slot, so left hand is absent!
        self.assertTrue(np.all(aug_pres[:, 1] == 0.0))
        self.assertTrue(np.all(aug_pres[:, 2] == 1.0))
        self.assertTrue(np.all(aug_seq[:, NUM_POSE_PTS:NUM_POSE_PTS + NUM_HAND_PTS, :] == 0.0))

    def test_resample_handles_short_and_long_sequences(self):
        lm, pr = _sample_frame()
        seq, pres = resample_sequence(np.repeat(lm[None], 12, axis=0), np.repeat(pr[None], 12, axis=0), target_len=40)
        self.assertEqual(seq.shape, (40, TOTAL_RAW_PTS, 3))
        self.assertEqual(pres.shape, (40, 3))

    def test_resting_hand_drop_removes_lower_hand(self):
        lm, pr = _sample_frame()
        # Move right hand noticeably lower (larger y) than left hand
        lm[NUM_POSE_PTS + NUM_HAND_PTS:, 1] += 0.25
        seq = np.repeat(lm[None], 25, axis=0)
        pres = np.repeat(pr[None], 25, axis=0)

        rng = np.random.default_rng(11)
        aug_seq, aug_pres = augment_sequence(
            seq, pres, rng=rng, mirror_prob=0.0, rotation_deg=0.0, scale_range=(1.0, 1.0),
            noise_std=0.0, hand_drop_prob=0.0, active_crop_prob=0.0, resting_hand_drop_prob=1.0,
        )
        self.assertTrue(np.all(aug_pres[:, 1] == 1.0))
        self.assertTrue(np.all(aug_pres[:, 2] == 0.0))
        self.assertTrue(np.all(aug_seq[:, NUM_POSE_PTS + NUM_HAND_PTS:, :] == 0.0))


if __name__ == "__main__":
    unittest.main()
