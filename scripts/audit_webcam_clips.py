"""
QA audit utility for recorded webcam landmark clips (.npz) in data/webcam_clips/.

Checks array shapes, NaN/Inf safety, minimum frame length, pose/hand landmark
presence rates, and Batch C target clip counts from docs/GUIDE_ANJALI.md.

Usage:
    python scripts/audit_webcam_clips.py
    python scripts/audit_webcam_clips.py --batch c --strict
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sign2voice.config_loader import load_config
from src.sign2voice.features import TOTAL_RAW_PTS

BATCH_A_SIGNS: tuple[str, ...] = (
    "alright", "bad", "biglarge", "brother", "clean", "cold", "doctor",
    "family", "father", "friend", "good", "goodafternoon", "goodevening", "goodmorning",
)
BATCH_B_SIGNS: tuple[str, ...] = (
    "goodnight", "happy", "he", "hello", "hospital", "hot", "house",
    "howareyou", "i", "medicine", "mother", "new", "old",
)
BATCH_C_SIGNS: tuple[str, ...] = (
    "sad", "school", "she", "sister", "smalllittle", "thankyou", "they",
    "time", "today", "tomorrow", "we", "yesterday", "you",
)

DEFAULT_TARGETS: dict[str, int] = {
    **{s: 4 for s in BATCH_A_SIGNS + BATCH_B_SIGNS + BATCH_C_SIGNS},
    "NEUTRAL": 5,
}


@dataclass
class ClipAuditResult:
    path: Path
    label: str
    frames: int
    pose_ratio: float
    hand_ratio: float
    issues: list[str]

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0


def audit_single_clip(
    npz_path: Path,
    neutral_label: str = "NEUTRAL",
    min_frames: int = 12,
    min_pose_ratio: float = 0.80,
    min_hand_ratio: float = 0.35,
) -> ClipAuditResult:
    """Validate one .npz clip against Sign2Voice training and live-serving invariants."""
    issues: list[str] = []
    label = npz_path.parent.name
    frames = 0
    pose_ratio = 0.0
    hand_ratio = 0.0

    try:
        with np.load(npz_path, allow_pickle=False) as data:
            if "label" in data:
                label = str(data["label"].item())
                if label != npz_path.parent.name:
                    issues.append(f"label mismatch (file='{label}', dir='{npz_path.parent.name}')")
            else:
                issues.append("missing 'label' key")

            if "raw_seq" not in data or "presence" not in data:
                issues.append("missing 'raw_seq' or 'presence'")
                return ClipAuditResult(npz_path, label, frames, pose_ratio, hand_ratio, issues)

            seq = np.asarray(data["raw_seq"], dtype=np.float32)
            pres = np.asarray(data["presence"], dtype=np.float32)
    except Exception as exc:
        issues.append(f"failed to load npz: {exc}")
        return ClipAuditResult(npz_path, label, frames, pose_ratio, hand_ratio, issues)

    if seq.ndim != 3 or seq.shape[1:] != (TOTAL_RAW_PTS, 3):
        issues.append(f"bad raw_seq shape {seq.shape}, expected (T, {TOTAL_RAW_PTS}, 3)")
        return ClipAuditResult(npz_path, label, frames, pose_ratio, hand_ratio, issues)

    frames = int(seq.shape[0])
    if pres.shape != (frames, 3):
        issues.append(f"bad presence shape {pres.shape}, expected ({frames}, 3)")
        return ClipAuditResult(npz_path, label, frames, pose_ratio, hand_ratio, issues)

    if not np.all(np.isfinite(seq)) or not np.all(np.isfinite(pres)):
        issues.append("non-finite values (NaN/Inf)")

    if frames < min_frames:
        issues.append(f"too short ({frames} frames < {min_frames})")

    if frames > 0:
        pose_ratio = float(np.mean(pres[:, 0] > 0.5))
        hand_ratio = float(np.mean(np.any(pres[:, 1:] > 0.5, axis=1)))
        if pose_ratio < min_pose_ratio:
            issues.append(f"low pose detection ({pose_ratio:.0%} < {min_pose_ratio:.0%})")
        if label != neutral_label and hand_ratio < min_hand_ratio:
            issues.append(f"low hand detection ({hand_ratio:.0%} < {min_hand_ratio:.0%})")

    return ClipAuditResult(npz_path, label, frames, pose_ratio, hand_ratio, issues)


def audit_directory(
    clips_dir: Path,
    target_labels: Iterable[str],
    neutral_label: str = "NEUTRAL",
    min_frames: int = 12,
) -> tuple[list[ClipAuditResult], dict[str, list[ClipAuditResult]]]:
    """Audit all .npz clips under clips_dir and group them by label."""
    results: list[ClipAuditResult] = []
    by_label: dict[str, list[ClipAuditResult]] = {lbl: [] for lbl in target_labels}

    if clips_dir.exists():
        for npz_path in sorted(clips_dir.rglob("*.npz")):
            res = audit_single_clip(npz_path, neutral_label=neutral_label, min_frames=min_frames)
            results.append(res)
            by_label.setdefault(res.label, []).append(res)

    return results, by_label


def _labels_for_batch(batch: str, core_classes: list[str], neutral_label: str) -> list[str]:
    if batch == "a":
        return [*BATCH_A_SIGNS, neutral_label]
    if batch == "b":
        return [*BATCH_B_SIGNS, neutral_label]
    if batch == "c":
        return [*BATCH_C_SIGNS, neutral_label]
    return [neutral_label, *core_classes]


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Sign2Voice webcam clips for QA readiness.")
    parser.add_argument("--clips-dir", type=Path, default=Path("data/webcam_clips"))
    parser.add_argument("--batch", choices=("a", "b", "c", "all"), default="c")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any clip fails or target counts are unmet")
    args = parser.parse_args()

    cfg = load_config()
    neutral_label = cfg["vocabulary"]["neutral_label"]
    core_classes = cfg["vocabulary"]["core_classes"]
    min_frames = int(cfg["features"].get("min_window_frames", 12))
    targets = _labels_for_batch(args.batch, core_classes, neutral_label)

    results, by_label = audit_directory(
        args.clips_dir,
        target_labels=targets,
        neutral_label=neutral_label,
        min_frames=min_frames,
    )

    bad_clips = [r for r in results if not r.ok]
    missing_targets = 0

    print(f"Sign2Voice Webcam Clip QA Audit (batch={args.batch}, dir={args.clips_dir})")
    print("-" * 72)
    print(f"{'Label':<16} {'Clips':>7} {'Target':>7} {'Valid':>7} {'AvgFrames':>10} {'Hand%':>8}")
    print("-" * 72)

    for lbl in targets:
        items = by_label.get(lbl, [])
        tgt = DEFAULT_TARGETS.get(lbl, 4)
        valid = sum(1 for r in items if r.ok)
        avg_f = f"{np.mean([r.frames for r in items]):.1f}" if items else "-"
        avg_h = f"{np.mean([r.hand_ratio for r in items]):.0%}" if items else "-"
        if valid < tgt:
            missing_targets += 1
        print(f"{lbl:<16} {len(items):>7} {tgt:>7} {valid:>7} {avg_f:>10} {avg_h:>8}")

    print("-" * 72)
    print(f"Total clips scanned: {len(results)} | Corrupt/failing clips: {len(bad_clips)} | Labels below target: {missing_targets}")

    if bad_clips:
        print("\nClip issues:")
        for r in bad_clips:
            print(f"  - {r.path}: {', '.join(r.issues)}")

    if args.strict and (bad_clips or missing_targets > 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
