"""
Guided Batch C recording runner for Anjali (docs/GUIDE_ANJALI.md).

Audits existing clips in data/webcam_clips/, skips words that already meet
their target count (4 per Batch C sign, 5 for NEUTRAL), prints the 4 camera
framing variations, and invokes scripts/record_webcam_clips.py for each
remaining label before running the strict QA audit.

Usage:
    python scripts/record_batch_c.py --dry-run
    python scripts/record_batch_c.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_webcam_clips import BATCH_C_SIGNS, DEFAULT_TARGETS, audit_directory
from src.sign2voice.config_loader import load_config

CAMERA_ANGLES: tuple[str, ...] = (
    "Clip 1: Straight Front (0 deg) — arm's length (~60 cm), natural speed",
    "Clip 2: Close-Up + Slight Shift — 15-20 cm closer, slightly off-center",
    "Clip 3: Slight Left Turn (~10-15 deg) — slightly slower + ~0.3s end hold",
    "Clip 4: Slight Right Turn (~10-15 deg) or ~15 cm farther back",
)


def build_recording_plan(
    clips_dir: Path,
    neutral_label: str = "NEUTRAL",
    min_frames: int = 12,
) -> list[tuple[str, int, int]]:
    """Return [(label, valid_existing, needed_clips), ...] for Batch C + NEUTRAL."""
    targets = [*BATCH_C_SIGNS, neutral_label]
    _, by_label = audit_directory(
        clips_dir,
        target_labels=targets,
        neutral_label=neutral_label,
        min_frames=min_frames,
    )
    plan: list[tuple[str, int, int]] = []
    for label in targets:
        valid = sum(1 for item in by_label.get(label, []) if item.ok)
        needed = max(0, DEFAULT_TARGETS.get(label, 4) - valid)
        if needed > 0:
            plan.append((label, valid, needed))
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description="Guided Batch C webcam clip recorder.")
    parser.add_argument("--clips-dir", type=Path, default=Path("data/webcam_clips"))
    parser.add_argument("--seconds", type=float, default=2.0, help="Seconds per clip")
    parser.add_argument("--dry-run", action="store_true", help="Print missing clips without opening webcam")
    args = parser.parse_args()

    cfg = load_config()
    neutral_label = cfg["vocabulary"]["neutral_label"]
    min_frames = int(cfg["features"].get("min_window_frames", 12))
    plan = build_recording_plan(args.clips_dir, neutral_label=neutral_label, min_frames=min_frames)

    if not plan:
        print("All Batch C signs and NEUTRAL already meet their valid clip targets!")
        return 0

    total_needed = sum(needed for _, _, needed in plan)
    print(f"Batch C recording plan: {len(plan)} labels remaining ({total_needed} clips total)")
    for label, valid, needed in plan:
        print(f"  - {label:<14} valid={valid}, record={needed}")

    if args.dry_run:
        return 0

    print("\nCamera angles to vary across clips:")
    for tip in CAMERA_ANGLES:
        print(f"  * {tip}")

    recorder_script = Path(__file__).resolve().parent / "record_webcam_clips.py"
    for label, valid, needed in plan:
        print(f"\n=== Next: '{label}' (valid={valid}, need={needed}) ===")
        choice = input("Press Enter to open webcam recorder, 's' to skip, or 'q' to quit: ").strip().lower()
        if choice == "q":
            break
        if choice == "s":
            continue

        cmd = [
            sys.executable,
            str(recorder_script),
            "--label",
            label,
            "--clips",
            str(needed),
            "--seconds",
            str(args.seconds),
            "--out-dir",
            str(args.clips_dir),
        ]
        subprocess.run(cmd, check=False)

    audit_script = Path(__file__).resolve().parent / "audit_webcam_clips.py"
    return subprocess.run(
        [sys.executable, str(audit_script), "--clips-dir", str(args.clips_dir), "--batch", "c", "--strict"],
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
