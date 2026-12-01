"""
Debounce / threshold state machine for Sign Language recognition.

A prediction is only "committed" (emitted to the frontend) once it:
    1. exceeds CONFIDENCE_THRESHOLD, AND
    2. has been predicted consistently for MIN_CONSECUTIVE_FRAMES in a row, AND
    3. is not simply repeating the immediately previous sign without a pause/transition.

The NEUTRAL/REST state (when hands are dropped or rest) acts as a delimiter:
after PAUSE_DURATION_SEC, it allows the user to repeat the same word or
smoothly progress to the next sign.
"""
import time
from config import (
    CONFIDENCE_THRESHOLD,
    MIN_CONSECUTIVE_FRAMES,
    NEUTRAL_LABEL,
    PAUSE_DURATION_SEC,
)


class GestureStateMachine:
    def __init__(self):
        self.current_label = None
        self.consecutive_count = 0
        self.last_committed_label = None
        self.neutral_start_time = None
        self.sentence_buffer = ""

    def update(self, label, confidence, has_hands=True):
        """
        Feed in the latest per-window prediction and whether hands are active.

        Returns:
            {
              "event": "none" | "word_committed" | "space_inserted",
              "label": str | None,
              "confidence": float | None,
              "sentence": str,
            }
        """
        result = {
            "event": "none",
            "label": None,
            "confidence": None,
            "sentence": self.sentence_buffer,
        }

        # If confidence is below threshold, treat as NEUTRAL / REST
        if confidence < CONFIDENCE_THRESHOLD:
            effective_label = NEUTRAL_LABEL
        else:
            effective_label = label

        # Track consecutive counts
        if effective_label == self.current_label:
            self.consecutive_count += 1
        else:
            self.current_label = effective_label
            self.consecutive_count = 1

        # Handle NEUTRAL / Pause
        if self.current_label == NEUTRAL_LABEL:
            if self.neutral_start_time is None:
                self.neutral_start_time = time.time()
            elif (time.time() - self.neutral_start_time) >= PAUSE_DURATION_SEC:
                # User paused long enough with hands down: allow repeating the same word next time
                self.last_committed_label = None
            return result
        else:
            self.neutral_start_time = None

        # Commit word once it clears the debounce count
        if (
            self.consecutive_count >= MIN_CONSECUTIVE_FRAMES
            and self.current_label != self.last_committed_label
        ):
            if self.sentence_buffer:
                self.sentence_buffer += " " + self.current_label
            else:
                self.sentence_buffer = self.current_label

            self.last_committed_label = self.current_label
            result["event"] = "word_committed"
            result["label"] = self.current_label
            result["confidence"] = confidence
            result["sentence"] = self.sentence_buffer

        return result

    def reset_sentence(self):
        self.sentence_buffer = ""
        self.last_committed_label = None
        self.current_label = None
        self.consecutive_count = 0
        self.neutral_start_time = None
