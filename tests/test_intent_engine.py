import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sign2voice.intent_engine import IntentEngine


class TestIntentEngine(unittest.TestCase):
    def _make_engine(self):
        return IntentEngine(
            ema_alpha=0.6,
            min_conf=0.55,
            margin_threshold=0.15,
            hold_seconds=0.40,
            cooldown_seconds=0.80,
            neutral_reset_seconds=0.80,
            max_dropped_frames=2,
            max_dropped_seconds=0.25,
            neutral_label="NEUTRAL",
        )

    def test_commits_after_hold_and_respects_repeat_guard(self):
        eng = self._make_engine()
        probs = {"hello": 0.85, "thankyou": 0.10, "NEUTRAL": 0.05}

        r0 = eng.update(probs, has_hands=True, timestamp=10.0)
        self.assertEqual(r0.event, "none")
        self.assertEqual(r0.reason, "holding")

        r1 = eng.update(probs, has_hands=True, timestamp=10.2)
        self.assertEqual(r1.event, "none")
        self.assertAlmostEqual(r1.hold_progress, 0.5, places=2)

        r2 = eng.update(probs, has_hands=True, timestamp=10.45)
        self.assertEqual(r2.event, "word_committed")
        self.assertEqual(r2.committed_label, "hello")
        self.assertEqual(r2.sentence, "hello")

        # Continuing to hold after cooldown must NOT duplicate "hello" without a NEUTRAL pause
        r3 = eng.update(probs, has_hands=True, timestamp=11.5)
        self.assertEqual(r3.event, "none")
        self.assertEqual(r3.reason, "awaiting_pause_to_repeat")

        # Pause in NEUTRAL for >= 0.80s unlocks repeating "hello"
        neutral = {"NEUTRAL": 0.90, "hello": 0.05, "thankyou": 0.05}
        eng.update(neutral, has_hands=True, timestamp=11.6)
        eng.update(neutral, has_hands=True, timestamp=12.5)

        eng.update(probs, has_hands=True, timestamp=12.6)
        r4 = eng.update(probs, has_hands=True, timestamp=13.05)
        self.assertEqual(r4.event, "word_committed")
        self.assertEqual(r4.sentence, "hello hello")

    def test_margin_gate_blocks_ambiguous_predictions(self):
        eng = self._make_engine()
        ambiguous = {"hello": 0.56, "thankyou": 0.44, "NEUTRAL": 0.0}
        res = eng.update(ambiguous, has_hands=True, timestamp=1.0)
        self.assertEqual(res.event, "none")
        self.assertEqual(res.reason, "below_margin")

    def test_dropped_frame_tolerance(self):
        eng = self._make_engine()
        probs = {"hello": 0.90, "NEUTRAL": 0.10}
        eng.update(probs, has_hands=True, timestamp=1.0)

        # 1 dropped frame within 0.25s should be tolerated
        r_drop1 = eng.update(None, has_hands=False, timestamp=1.05)
        self.assertEqual(r_drop1.reason, "dropped_frame_tolerated")

        # Exceeding max_dropped_frames (> 2) resets to no_hands
        eng.update(None, has_hands=False, timestamp=1.08)
        r_lost = eng.update(None, has_hands=False, timestamp=1.10)
        self.assertEqual(r_lost.reason, "no_hands")
        self.assertEqual(r_lost.label, "NEUTRAL")

    def test_reset_sentence_clears_buffer(self):
        eng = self._make_engine()
        probs = {"good": 0.90, "NEUTRAL": 0.10}
        eng.update(probs, has_hands=True, timestamp=0.0)
        eng.update(probs, has_hands=True, timestamp=0.5)
        self.assertEqual(eng.sentence_buffer, "good")
        eng.reset_sentence()
        self.assertEqual(eng.sentence_buffer, "")

    def test_undo_last_word(self):
        eng = self._make_engine()
        eng.sentence_buffer = "hello good thankyou"
        updated = eng.undo_last_word()
        self.assertEqual(updated, "hello good")
        self.assertEqual(eng.undo_last_word(), "hello")
        self.assertEqual(eng.undo_last_word(), "")
        self.assertEqual(eng.undo_last_word(), "")


if __name__ == "__main__":
    unittest.main()
