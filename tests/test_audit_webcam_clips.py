import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_webcam_clips import BATCH_C_SIGNS, audit_directory, audit_single_clip
from scripts.record_batch_c import build_recording_plan
from src.sign2voice.features import TOTAL_RAW_PTS


def _save_clip(path: Path, label: str, frames: int, has_pose: bool = True, has_hand: bool = True, seq_pts: int = TOTAL_RAW_PTS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_seq = np.zeros((frames, seq_pts, 3), dtype=np.float32)
    presence = np.zeros((frames, 3), dtype=np.float32)
    if has_pose:
        presence[:, 0] = 1.0
    if has_hand:
        presence[:, 1] = 1.0
    np.savez(path, label=np.array(label), raw_seq=raw_seq, presence=presence)


class TestAuditWebcamClips(unittest.TestCase):
    def test_valid_active_and_neutral_clips_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active_path = root / "thankyou" / "thankyou_1.npz"
            neutral_path = root / "NEUTRAL" / "NEUTRAL_1.npz"
            _save_clip(active_path, "thankyou", frames=24, has_pose=True, has_hand=True)
            _save_clip(neutral_path, "NEUTRAL", frames=24, has_pose=True, has_hand=False)

            res_active = audit_single_clip(active_path)
            res_neutral = audit_single_clip(neutral_path)
            self.assertTrue(res_active.ok, res_active.issues)
            self.assertTrue(res_neutral.ok, res_neutral.issues)

            results, by_label = audit_directory(root, target_labels=["thankyou", "NEUTRAL"])
            self.assertEqual(len(results), 2)
            self.assertEqual(len(by_label["thankyou"]), 1)
            self.assertEqual(len(by_label["NEUTRAL"]), 1)

    def test_short_or_handless_active_clip_flags_issues(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            short_path = root / "sad" / "sad_1.npz"
            no_hand_path = root / "sad" / "sad_2.npz"
            bad_shape_path = root / "sad" / "sad_3.npz"
            _save_clip(short_path, "sad", frames=6, has_pose=True, has_hand=True)
            _save_clip(no_hand_path, "sad", frames=20, has_pose=True, has_hand=False)
            _save_clip(bad_shape_path, "sad", frames=20, seq_pts=21)

            self.assertFalse(audit_single_clip(short_path).ok)
            self.assertFalse(audit_single_clip(no_hand_path).ok)
            self.assertFalse(audit_single_clip(bad_shape_path).ok)

    def test_build_recording_plan_counts_remaining_batch_c_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(3):
                _save_clip(root / "thankyou" / f"thankyou_{i}.npz", "thankyou", frames=20)
            for i in range(5):
                _save_clip(root / "NEUTRAL" / f"NEUTRAL_{i}.npz", "NEUTRAL", frames=20, has_hand=False)

            plan = dict((lbl, need) for lbl, _, need in build_recording_plan(root))
            self.assertEqual(len(plan), len(BATCH_C_SIGNS))
            self.assertEqual(plan["thankyou"], 1)
            self.assertEqual(plan["sad"], 4)
            self.assertNotIn("NEUTRAL", plan)


if __name__ == "__main__":
    unittest.main()
