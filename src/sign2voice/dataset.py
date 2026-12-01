"""
Dataset loading, NEUTRAL sample construction, and leakage-free train/val/test splitting.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.sign2voice.features import (
    NUM_HAND_PTS,
    NUM_POSE_PTS,
    TOTAL_RAW_PTS,
    raw_sequence_from_parquet_df,
)


@dataclass
class ClipSample:
    sample_id: str
    label: str
    raw_seq: np.ndarray     # (T, 49, 3)
    presence: np.ndarray    # (T, 3)
    source: str             # "parquet" | "webcam" | "synth_neutral"
    group_id: str           # Used for leakage-free grouping when available


def load_parquet_dataset(
    keypoints_dir: str | Path,
    allowed_classes: set[str] | None = None,
    min_frames: int = 10,
) -> list[ClipSample]:
    """
    Load InHouse Dataset .parquet clips filtered to allowed_classes.
    Walks directories with os.scandir and skips disallowed sign folders early
    to keep Google Drive scans fast.
    """
    import os
    import pandas as pd

    root = Path(keypoints_dir)
    parquet_paths: list[tuple[str, Path]] = []

    def _scan(dir_path: Path) -> None:
        with os.scandir(dir_path) as it:
            for entry in sorted(it, key=lambda e: e.name):
                if entry.is_dir():
                    # If this folder contains .parquet files directly, it is a sign class folder;
                    # if allowed_classes is set and its name is neither a category nor an allowed sign,
                    # check if it has subdirectories before skipping.
                    p = Path(entry.path)
                    if allowed_classes is not None and entry.name not in allowed_classes:
                        # Only descend if it contains sub-directories (e.g. category folder)
                        has_subdirs = any(sub.is_dir() for sub in os.scandir(p))
                        if not has_subdirs:
                            continue
                    _scan(p)
                elif entry.is_file() and entry.name.endswith(".parquet"):
                    lbl = dir_path.name
                    if allowed_classes is None or lbl in allowed_classes:
                        parquet_paths.append((lbl, Path(entry.path)))

    _scan(root)
    samples: list[ClipSample] = []

    for idx, (label, p) in enumerate(parquet_paths):
        df = pd.read_parquet(p)
        seq, pres = raw_sequence_from_parquet_df(df)
        if len(seq) < min_frames:
            continue
        # Ensure at least one hand was detected in the clip
        if not np.any(pres[:, 1:] > 0.5):
            continue

        samples.append(
            ClipSample(
                sample_id=f"{label}/{p.name}",
                label=label,
                raw_seq=seq,
                presence=pres,
                source="parquet",
                group_id=f"{label}/{p.stem}",
            )
        )
        if (idx + 1) % 200 == 0:
            print(f"[dataset] Loaded {idx + 1} / {len(parquet_paths)} parquet files...")
    return samples


def load_webcam_npz_clips(
    webcam_dir: str | Path,
    allowed_classes: set[str] | None = None,
    neutral_label: str = "NEUTRAL",
    neutral_only: bool = True,
) -> list[ClipSample]:
    """Load user-recorded webcam .npz clips created by scripts/record_webcam_clips.py."""
    root = Path(webcam_dir)
    if not root.exists():
        return []

    samples: list[ClipSample] = []
    for npz_path in sorted(root.rglob("*.npz")):
        data = np.load(npz_path, allow_pickle=False)
        label = str(data["label"].item()) if "label" in data else npz_path.parent.name
        if neutral_only and label != neutral_label:
            continue
        if allowed_classes is not None and label != neutral_label and label not in allowed_classes:
            continue
        seq = data["raw_seq"].astype(np.float32)
        pres = data["presence"].astype(np.float32)
        if len(seq) < 5:
            continue
        samples.append(
            ClipSample(
                sample_id=f"webcam/{label}/{npz_path.name}",
                label=label,
                raw_seq=seq,
                presence=pres,
                source="webcam",
                group_id=f"webcam/{npz_path.stem}",
            )
        )
    return samples


def synthesize_neutral_clips(
    active_samples: list[ClipSample],
    count: int = 120,
    neutral_label: str = "NEUTRAL",
    seed: int = 42,
) -> list[ClipSample]:
    """
    Generate synthetic NEUTRAL (non-signing) clips so the model learns an explicit
    resting / no-gesture class even before the user records webcam negatives:
      1) Pose-only / hands-dropped frames (no hands detected)
      2) Frozen single-frame hands with tiny resting micro-tremor (non-signing pause)
    """
    if not active_samples or count <= 0:
        return []

    rng = np.random.default_rng(seed)
    out: list[ClipSample] = []

    for i in range(count):
        base = active_samples[int(rng.integers(0, len(active_samples)))]
        t_len = int(rng.integers(20, 46))
        mode = i % 3

        if mode == 0:
            # Hands completely out of frame (pose only + tiny breathing jitter)
            frame_idx = int(rng.integers(0, len(base.raw_seq)))
            pose_pt = base.raw_seq[frame_idx : frame_idx + 1, :NUM_POSE_PTS, :].copy()
            seq = np.zeros((t_len, TOTAL_RAW_PTS, 3), dtype=np.float32)
            seq[:, :NUM_POSE_PTS, :] = np.repeat(pose_pt, t_len, axis=0)
            seq[:, :NUM_POSE_PTS, :] += rng.normal(0.0, 0.002, size=(t_len, NUM_POSE_PTS, 3)).astype(np.float32)
            pres = np.zeros((t_len, 3), dtype=np.float32)
            pres[:, 0] = base.presence[frame_idx, 0]
        elif mode == 1:
            # Static resting hand(s) from the first/last neutral frame with tiny idle tremor
            edge_idx = 0 if rng.random() < 0.5 else len(base.raw_seq) - 1
            static_lm = base.raw_seq[edge_idx : edge_idx + 1].copy()
            static_pr = base.presence[edge_idx : edge_idx + 1].copy()
            seq = np.repeat(static_lm, t_len, axis=0)
            pres = np.repeat(static_pr, t_len, axis=0)
            seq += rng.normal(0.0, 0.0025, size=seq.shape).astype(np.float32)
            for g_idx, g_slice in (
                (0, slice(0, NUM_POSE_PTS)),
                (1, slice(NUM_POSE_PTS, NUM_POSE_PTS + NUM_HAND_PTS)),
                (2, slice(NUM_POSE_PTS + NUM_HAND_PTS, TOTAL_RAW_PTS)),
            ):
                if pres[0, g_idx] < 0.5:
                    seq[:, g_slice, :] = 0.0
        else:
            # All zeros (blank / camera blocked)
            seq = np.zeros((t_len, TOTAL_RAW_PTS, 3), dtype=np.float32)
            pres = np.zeros((t_len, 3), dtype=np.float32)

        out.append(
            ClipSample(
                sample_id=f"synth_neutral/{i:04d}",
                label=neutral_label,
                raw_seq=seq,
                presence=pres,
                source="synth_neutral",
                group_id=f"synth_neutral/{i:04d}",
            )
        )
    return out


def split_dataset(
    samples: list[ClipSample],
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[ClipSample]]:
    """
    Stratified train / val / test split ensuring each class appears in train and
    keeping val & test strictly separate.
    """
    from sklearn.model_selection import StratifiedShuffleSplit

    train_r, val_r, test_r = split_ratios
    if not np.isclose(train_r + val_r + test_r, 1.0, atol=1e-4):
        raise ValueError(f"split_ratios must sum to 1.0, got {split_ratios}")

    labels = np.array([s.label for s in samples])
    indices = np.arange(len(samples))

    # First split: train vs (val + test)
    rest_r = val_r + test_r
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=rest_r, random_state=seed)
    train_idx, rest_idx = next(sss1.split(indices, labels))

    # Second split: val vs test
    rest_labels = labels[rest_idx]
    test_frac_of_rest = test_r / rest_r
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=test_frac_of_rest, random_state=seed + 1)
    val_rel, test_rel = next(sss2.split(rest_idx, rest_labels))

    val_idx = rest_idx[val_rel]
    test_idx = rest_idx[test_rel]

    return {
        "train": [samples[i] for i in train_idx],
        "val": [samples[i] for i in val_idx],
        "test": [samples[i] for i in test_idx],
    }
