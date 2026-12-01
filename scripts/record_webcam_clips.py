"""
Record personal webcam landmark clips (.npz) for NEUTRAL negatives or real-world
test/fine-tune samples using the exact same HolisticTracker as live serving.

Examples:
    python scripts/record_webcam_clips.py --label NEUTRAL --clips 10 --seconds 2.0
    python scripts/record_webcam_clips.py --label hello --clips 3 --seconds 2.0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sign2voice.config_loader import load_config
from src.sign2voice.landmark_extractor import HolisticTracker


def main() -> None:
    parser = argparse.ArgumentParser(description="Record webcam landmark clips for Sign2Voice.")
    parser.add_argument("--label", required=True, help="Class name (e.g. NEUTRAL, hello, thankyou)")
    parser.add_argument("--clips", type=int, default=3, help="Number of clips to record")
    parser.add_argument("--seconds", type=float, default=2.0, help="Duration per clip in seconds")
    parser.add_argument("--out-dir", type=Path, default=Path("data/webcam_clips"))
    args = parser.parse_args()

    cfg = load_config()
    mp_cfg = cfg["mediapipe"]
    tracker = HolisticTracker(
        model_complexity=mp_cfg["model_complexity"],
        min_detection_confidence=mp_cfg["min_detection_confidence"],
        min_tracking_confidence=mp_cfg["min_tracking_confidence"],
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam (index 0).")

    out_label_dir = args.out_dir / args.label
    out_label_dir.mkdir(parents=True, exist_ok=True)

    print(f"Recording {args.clips} clip(s) of '{args.label}' ({args.seconds}s each).")
    print("Press SPACE to start each clip, or Q to quit.")

    saved = 0
    try:
        while saved < args.clips:
            ok, frame = cap.read()
            if not ok:
                continue
            disp = cv2.flip(frame, 1)
            cv2.putText(
                disp,
                f"Label: {args.label} | Saved: {saved}/{args.clips} | Press SPACE to record",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 180),
                2,
            )
            cv2.imshow("Sign2Voice Clip Recorder", disp)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key != ord(" "):
                continue

            # Brief 0.6s countdown
            for tick in ("3", "2", "1"):
                ok, frame = cap.read()
                if ok:
                    d = cv2.flip(frame, 1)
                    cv2.putText(d, f"Starting {tick}...", (220, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 200, 255), 3)
                    cv2.imshow("Sign2Voice Clip Recorder", d)
                    cv2.waitKey(200)

            seq, pres = [], []
            t_end = time.time() + args.seconds
            while time.time() < t_end:
                ok, frame = cap.read()
                if not ok:
                    continue
                lm = tracker.extract(frame)
                seq.append(lm.raw_49x3)
                pres.append(lm.presence_3)

                d = cv2.flip(frame, 1)
                cv2.putText(d, f"RECORDING '{args.label}'...", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
                cv2.imshow("Sign2Voice Clip Recorder", d)
                cv2.waitKey(1)

            if len(seq) >= 8:
                stamp = int(time.time() * 1000)
                out_file = out_label_dir / f"{args.label}_{stamp}.npz"
                np.savez(
                    out_file,
                    label=np.array(args.label),
                    raw_seq=np.stack(seq).astype(np.float32),
                    presence=np.stack(pres).astype(np.float32),
                )
                saved += 1
                print(f"  Saved {out_file} ({len(seq)} frames)")
            else:
                print("  Clip too short, skipped.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()


if __name__ == "__main__":
    main()
