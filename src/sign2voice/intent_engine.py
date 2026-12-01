"""
6-layer Temporal Intent Engine for Sign2Voice (adapted from GestureGrasp / serbot).

Converts noisy per-window probabilities into clean, stable committed words:
  1. EMA probability smoothing across consecutive windows
  2. Confidence threshold gate (>= min_conf)
  3. Top-1 vs runner-up margin gate (>= margin_threshold)
  4. Wall-clock hold duration (FPS-independent)
  5. Dropped-hand tolerance (bounded by both frame count and elapsed seconds)
  6. Refractory cooldown + NEUTRAL pause delimiter before repeating the same word
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class IntentResult:
    event: str                       # "none" | "word_committed"
    label: str                       # live top-1 smoothed label (or neutral_label)
    confidence: float                # top-1 smoothed confidence
    margin: float                    # top-1 minus top-2 smoothed probability
    hold_progress: float             # 0.0 -> 1.0 towards committing
    committed_label: str | None
    committed_confidence: float | None
    sentence: str
    top3: list[dict[str, float | str]] = field(default_factory=list)
    reason: str = ""


class IntentEngine:
    """Deterministic perception-to-word mediator."""

    def __init__(
        self,
        ema_alpha: float = 0.55,
        min_conf: float = 0.55,
        margin_threshold: float = 0.15,
        hold_seconds: float = 0.38,
        cooldown_seconds: float = 0.80,
        neutral_reset_seconds: float = 0.80,
        max_dropped_frames: int = 2,
        max_dropped_seconds: float = 0.25,
        neutral_label: str = "NEUTRAL",
    ):
        self.ema_alpha = float(ema_alpha)
        self.min_conf = float(min_conf)
        self.margin_threshold = float(margin_threshold)
        self.hold_seconds = float(hold_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.neutral_reset_seconds = float(neutral_reset_seconds)
        self.max_dropped_frames = int(max_dropped_frames)
        self.max_dropped_seconds = float(max_dropped_seconds)
        self.neutral_label = str(neutral_label)

        self._smoothed: dict[str, float] = {}
        self._candidate: str | None = None
        self._candidate_start: float = 0.0
        self._last_hand_time: float | None = None
        self._dropped_frames: int = 0
        self._neutral_start: float | None = None
        self._last_committed_label: str | None = None
        self._last_commit_time: float = -1e9
        self.sentence_buffer: str = ""

    def reset_sentence(self) -> None:
        self.sentence_buffer = ""
        self._last_committed_label = None
        self._candidate = None
        self._candidate_start = 0.0
        self._neutral_start = None

    def undo_last_word(self) -> str:
        """Remove the last committed word from sentence_buffer and return updated sentence."""
        words = self.sentence_buffer.split()
        if words:
            words.pop()
        self.sentence_buffer = " ".join(words)
        self._last_committed_label = words[-1] if words else None
        self._candidate = None
        self._candidate_start = 0.0
        return self.sentence_buffer

    def reset(self) -> None:
        self._smoothed.clear()
        self._last_hand_time = None
        self._dropped_frames = 0
        self._last_commit_time = -1e9
        self.reset_sentence()

    def _enter_neutral(self, now: float) -> None:
        self._candidate = None
        self._candidate_start = 0.0
        if self._neutral_start is None:
            self._neutral_start = now
        elif (now - self._neutral_start) >= self.neutral_reset_seconds:
            self._last_committed_label = None

    def update(
        self,
        raw_probs: dict[str, float] | None,
        has_hands: bool = True,
        timestamp: float | None = None,
    ) -> IntentResult:
        now = time.time() if timestamp is None else float(timestamp)

        # 1. Dropped-hand handling (tolerates brief MediaPipe tracking blips)
        if not has_hands or not raw_probs:
            self._dropped_frames += 1
            gap = 0.0 if self._last_hand_time is None else (now - self._last_hand_time)
            hand_lost = (
                self._dropped_frames > self.max_dropped_frames
                or gap >= self.max_dropped_seconds
            )
            if hand_lost:
                self._smoothed.clear()
                self._enter_neutral(now)
                return IntentResult(
                    event="none",
                    label=self.neutral_label,
                    confidence=0.0,
                    margin=0.0,
                    hold_progress=0.0,
                    committed_label=None,
                    committed_confidence=None,
                    sentence=self.sentence_buffer,
                    top3=[],
                    reason="no_hands",
                )
            # Within tolerance: keep previous hold state alive without advancing commit
            return IntentResult(
                event="none",
                label=self._candidate or self.neutral_label,
                confidence=self._smoothed.get(self._candidate, 0.0) if self._candidate else 0.0,
                margin=0.0,
                hold_progress=0.0,
                committed_label=None,
                committed_confidence=None,
                sentence=self.sentence_buffer,
                top3=[],
                reason="dropped_frame_tolerated",
            )

        self._dropped_frames = 0
        self._last_hand_time = now

        # 2. EMA probability smoothing
        all_labels = set(self._smoothed.keys()) | set(raw_probs.keys())
        alpha = self.ema_alpha
        if not self._smoothed:
            self._smoothed = {k: float(raw_probs.get(k, 0.0)) for k in all_labels}
        else:
            for k in all_labels:
                prev = self._smoothed.get(k, 0.0)
                curr = float(raw_probs.get(k, 0.0))
                self._smoothed[k] = alpha * curr + (1.0 - alpha) * prev

        ranked = sorted(self._smoothed.items(), key=lambda kv: kv[1], reverse=True)
        top1_label, top1_conf = ranked[0]
        top2_conf = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = max(0.0, top1_conf - top2_conf)
        top3 = [{"label": lbl, "confidence": round(float(p), 4)} for lbl, p in ranked[:3]]

        # 3. Check NEUTRAL / confidence / margin gates
        if top1_label == self.neutral_label:
            self._enter_neutral(now)
            return IntentResult(
                event="none",
                label=self.neutral_label,
                confidence=float(top1_conf),
                margin=float(margin),
                hold_progress=0.0,
                committed_label=None,
                committed_confidence=None,
                sentence=self.sentence_buffer,
                top3=top3,
                reason="neutral_class",
            )

        if top1_conf < self.min_conf:
            self._enter_neutral(now)
            return IntentResult(
                event="none",
                label=top1_label,
                confidence=float(top1_conf),
                margin=float(margin),
                hold_progress=0.0,
                committed_label=None,
                committed_confidence=None,
                sentence=self.sentence_buffer,
                top3=top3,
                reason="below_min_conf",
            )

        if margin < self.margin_threshold:
            # Ambiguous between two signs; reset hold without marking neutral repeat reset
            self._candidate = None
            self._candidate_start = 0.0
            return IntentResult(
                event="none",
                label=top1_label,
                confidence=float(top1_conf),
                margin=float(margin),
                hold_progress=0.0,
                committed_label=None,
                committed_confidence=None,
                sentence=self.sentence_buffer,
                top3=top3,
                reason="below_margin",
            )

        # Active valid sign candidate
        self._neutral_start = None

        # 4. Cooldown & repeat-without-pause guard
        if (now - self._last_commit_time) < self.cooldown_seconds:
            return IntentResult(
                event="none",
                label=top1_label,
                confidence=float(top1_conf),
                margin=float(margin),
                hold_progress=0.0,
                committed_label=None,
                committed_confidence=None,
                sentence=self.sentence_buffer,
                top3=top3,
                reason="cooldown",
            )

        if top1_label == self._last_committed_label:
            return IntentResult(
                event="none",
                label=top1_label,
                confidence=float(top1_conf),
                margin=float(margin),
                hold_progress=1.0,
                committed_label=None,
                committed_confidence=None,
                sentence=self.sentence_buffer,
                top3=top3,
                reason="awaiting_pause_to_repeat",
            )

        # 5. Wall-clock hold integration
        if self._candidate != top1_label:
            self._candidate = top1_label
            self._candidate_start = now

        held = now - self._candidate_start
        progress = 1.0 if self.hold_seconds <= 0 else min(1.0, held / self.hold_seconds)

        if held >= self.hold_seconds:
            if self.sentence_buffer:
                self.sentence_buffer += " " + top1_label
            else:
                self.sentence_buffer = top1_label

            self._last_committed_label = top1_label
            self._last_commit_time = now
            self._candidate = None
            self._candidate_start = 0.0

            return IntentResult(
                event="word_committed",
                label=top1_label,
                confidence=float(top1_conf),
                margin=float(margin),
                hold_progress=1.0,
                committed_label=top1_label,
                committed_confidence=float(top1_conf),
                sentence=self.sentence_buffer,
                top3=top3,
                reason="committed",
            )

        return IntentResult(
            event="none",
            label=top1_label,
            confidence=float(top1_conf),
            margin=float(margin),
            hold_progress=float(progress),
            committed_label=None,
            committed_confidence=None,
            sentence=self.sentence_buffer,
            top3=top3,
            reason="holding",
        )
