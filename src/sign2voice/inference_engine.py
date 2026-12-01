"""
Sequence buffering and model inference engine for Sign2Voice.

Auto-selects:
  - v2 mode when models/sign_model.keras + models/metadata.json + models/scaler.npz exist
    (uses wall-clock SequenceBuffer, shared Feature Set 2.0, scaling, and temperature T)
  - legacy mode otherwise, falling back to sign_language_model.keras with fixed [lh, pose, rh] order.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.sign2voice.config_loader import load_config, resolve_project_path
from src.sign2voice.features import (
    FEATURE_VERSION,
    NUM_HAND_PTS,
    NUM_POSE_PTS,
    SUPPORTED_FEATURE_VERSIONS,
    TOTAL_FEATURE_DIM,
    TOTAL_FEATURE_DIM_V2,
    TOTAL_RAW_PTS,
    extract_sequence_features,
)
from src.sign2voice.landmark_extractor import FrameLandmarks

# Default 262-class fallback labels (matches legacy sign_language_model.keras)
LEGACY_ACTIONS: tuple[str, ...] = (
    "actor", "adult", "afternoon", "alive", "alright", "animal", "artist", "attack", "author", "baby",
    "bad", "bag", "ball", "bank", "bathroom", "beautiful", "bed", "bedroom", "bicycle", "biglarge",
    "bill", "bird", "black", "blind", "blue", "boat", "book", "box", "boy", "brother",
    "brown", "bus", "camera", "car", "card", "cat", "cellphone", "chair", "cheap", "child",
    "city", "clean", "clock", "clothing", "cold", "colour", "computer", "cool", "court", "cow",
    "crowd", "curved", "daughter", "dead", "deaf", "death", "deep", "dirty", "doctor", "dog",
    "door", "dream", "dress", "dry", "election", "energy", "evening", "exercise", "exmonsoon", "expensive",
    "fall", "family", "famous", "fan", "fast", "father", "female", "fish", "flat", "friday",
    "friend", "gift", "girl", "god", "good", "goodafternoon", "goodevening", "goodmorning", "goodnight", "grandfather",
    "grandmother", "green", "grey", "ground", "gun", "happy", "hard", "hat", "he", "healthy",
    "heavy", "hello", "high", "horse", "hospital", "hot", "hour", "house", "howareyou", "husband",
    "i", "india", "it", "job", "key", "king", "kitchen", "lamp", "laptop", "lawyer",
    "letter", "library", "light", "location", "lock", "long", "loose", "loud", "low", "male",
    "man", "manager", "market", "marriage", "mean", "medicine", "minute", "monday", "money", "month",
    "morning", "mother", "mouse", "narrow", "neighbour", "new", "newspaper", "nice", "night", "office",
    "old", "orange", "page", "paint", "pant", "paper", "parent", "park", "patient", "peace",
    "pen", "pencil", "photograph", "pink", "plane", "player", "pleased", "pocket", "police", "poor",
    "president", "price", "priest", "queen", "quiet", "raceethnicity", "radio", "red", "religion", "reporter",
    "restaurant", "rich", "ring", "sad", "saturday", "school", "science", "screen", "season", "second",
    "secretary", "shallow", "she", "shirt", "shoes", "short", "sick", "sign", "sister", "skirt",
    "slow", "smalllittle", "soap", "soft", "soldier", "son", "sport", "spring", "storeorshop", "streetorroad",
    "strong", "student", "suit", "summer", "sunday", "table", "tall", "teacher", "team", "technology",
    "telephone", "television", "temple", "thankyou", "they", "thick", "thin", "thursday", "tight", "time",
    "today", "tomorrow", "tool", "train", "trainstation", "trainticket", "transportation", "truck", "tshirt", "tuesday",
    "ugly", "university", "waiter", "war", "warm", "we", "weak", "wednesday", "week", "wet",
    "white", "wide", "wife", "window", "winter", "woman", "year", "yellow", "yesterday", "you",
    "young", "youplural",
)


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=-1, keepdims=True)).astype(np.float32)


def _compute_hand_motion(seq: np.ndarray, pres: np.ndarray) -> np.ndarray:
    """
    Compute shoulder-width-normalized per-frame XY displacement of detected hands
    (falling back to pose wrists when hands drop out) between consecutive frames.
    """
    n = len(seq)
    motion = np.zeros(n, dtype=np.float32)
    if n < 2:
        return motion

    sh_width = np.linalg.norm(seq[:, 1, :2] - seq[:, 2, :2], axis=1)
    pose_ok = (pres[:, 0] > 0.5) & (sh_width > 0.05)
    ref_scale = np.where(pose_ok, sh_width, 0.25).astype(np.float32)

    lh_slice = slice(NUM_POSE_PTS, NUM_POSE_PTS + NUM_HAND_PTS)
    rh_slice = slice(NUM_POSE_PTS + NUM_HAND_PTS, TOTAL_RAW_PTS)

    for t in range(1, n):
        dists: list[float] = []
        if pres[t, 1] > 0.5 and pres[t - 1, 1] > 0.5:
            d_lh = np.linalg.norm(seq[t, lh_slice, :2] - seq[t - 1, lh_slice, :2], axis=1)
            dists.append(float(np.mean(d_lh)))
        if pres[t, 2] > 0.5 and pres[t - 1, 2] > 0.5:
            d_rh = np.linalg.norm(seq[t, rh_slice, :2] - seq[t - 1, rh_slice, :2], axis=1)
            dists.append(float(np.mean(d_rh)))
        if not dists and pres[t, 0] > 0.5 and pres[t - 1, 0] > 0.5:
            d_w = np.linalg.norm(seq[t, 5:7, :2] - seq[t - 1, 5:7, :2], axis=1)
            dists.append(float(np.mean(d_w)))
        if dists:
            motion[t] = float(np.mean(dists)) / float(ref_scale[t])
    return motion


def trim_active_window(
    timestamps: np.ndarray,
    raw_seq: np.ndarray,
    presence: np.ndarray,
    min_frames: int = 12,
    motion_threshold: float = 0.020,
    pad_frames: int = 2,
    tail_seconds: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Trim leading/trailing empty-hand and idle rest frames from a sliding window
    so signs align to the active stroke before resampling, while preserving static
    posture holds (up to tail_seconds) and motionless NEUTRAL baselines.
    """
    n = len(raw_seq)
    if n <= min_frames:
        return raw_seq, presence

    # 1. Strip outer empty-hand margins while keeping a small context pad
    hand_present = (presence[:, 1] > 0.5) | (presence[:, 2] > 0.5)
    hand_idx = np.flatnonzero(hand_present)
    if len(hand_idx) == 0:
        return raw_seq, presence

    start = max(0, int(hand_idx[0]) - pad_frames)
    end = min(n, int(hand_idx[-1]) + 1 + pad_frames)
    if end - start < min_frames:
        deficit = min_frames - (end - start)
        expand_left = min(start, deficit // 2)
        start -= expand_left
        end = min(n, end + (deficit - expand_left))
        if end - start < min_frames:
            start = max(0, end - min_frames)

    ts_sub = timestamps[start:end]
    seq_sub = raw_seq[start:end]
    pres_sub = presence[start:end]
    m = len(seq_sub)
    if m <= min_frames:
        return seq_sub, pres_sub

    # 2. Trim leading stillness and long (> tail_seconds) idle tails
    motion = _compute_hand_motion(seq_sub, pres_sub)
    active_idx = np.flatnonzero(motion >= motion_threshold)
    if len(active_idx) < 3:
        # Motionless NEUTRAL or steady held pose: preserve full hand-visible window
        return seq_sub, pres_sub

    act_start = max(0, int(active_idx[0]) - pad_frames)
    last_active = int(active_idx[-1])

    tail_deadline = float(ts_sub[last_active]) + float(tail_seconds)
    act_end = min(m, last_active + 1 + pad_frames)
    while act_end < m and float(ts_sub[act_end]) <= tail_deadline:
        act_end += 1

    if act_end - act_start < min_frames:
        needed = min_frames - (act_end - act_start)
        add_tail = min(m - act_end, needed)
        act_end += add_tail
        needed -= add_tail
        if needed > 0:
            act_start = max(0, act_start - needed)

    if act_end - act_start < min_frames:
        return seq_sub, pres_sub

    return seq_sub[act_start:act_end], pres_sub[act_start:act_end]


class SequenceBuffer:
    """
    Time-based rolling window of raw landmarks for v2 + frame-count deque for legacy.
    """

    def __init__(
        self,
        window_seconds: float = 1.8,
        min_window_frames: int = 10,
        legacy_maxlen: int = 30,
        legacy_min_ready: int = 15,
        legacy_max_frames: int = 80,
        active_trim_enabled: bool = True,
        active_motion_threshold: float = 0.020,
        active_trim_pad_frames: int = 2,
        active_trim_tail_seconds: float = 0.50,
    ):
        self.window_seconds = float(window_seconds)
        self.min_window_frames = int(min_window_frames)
        self.legacy_maxlen = int(legacy_maxlen)
        self.legacy_min_ready = int(legacy_min_ready)
        self.legacy_max_frames = int(legacy_max_frames)
        self.active_trim_enabled = bool(active_trim_enabled)
        self.active_motion_threshold = float(active_motion_threshold)
        self.active_trim_pad_frames = int(active_trim_pad_frames)
        self.active_trim_tail_seconds = float(active_trim_tail_seconds)

        self._v2_frames: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=120)
        self._legacy_frames: deque[np.ndarray] = deque(maxlen=self.legacy_maxlen)

    def push(self, lm: FrameLandmarks, timestamp: float | None = None) -> None:
        now = time.time() if timestamp is None else float(timestamp)
        self._v2_frames.append((now, lm.raw_49x3, lm.presence_3))
        cutoff = now - self.window_seconds
        while len(self._v2_frames) > self.min_window_frames and self._v2_frames[0][0] < cutoff:
            self._v2_frames.popleft()

        self._legacy_frames.append(lm.legacy_141)

    def is_ready(self, mode: str) -> bool:
        if mode == "v2":
            return len(self._v2_frames) >= self.min_window_frames
        return len(self._legacy_frames) >= self.legacy_min_ready

    def window_has_hands(self) -> bool:
        """True if at least one frame in the current v2 window detected a hand."""
        return any(float(p[1] > 0.5 or p[2] > 0.5) for _, _, p in self._v2_frames)

    def as_v2_raw(self, trim_active: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
        ts = np.array([f[0] for f in self._v2_frames], dtype=np.float64)
        seq = np.stack([f[1] for f in self._v2_frames]).astype(np.float32)
        pres = np.stack([f[2] for f in self._v2_frames]).astype(np.float32)
        do_trim = self.active_trim_enabled if trim_active is None else bool(trim_active)
        if not do_trim:
            return seq, pres
        return trim_active_window(
            timestamps=ts,
            raw_seq=seq,
            presence=pres,
            min_frames=self.min_window_frames,
            motion_threshold=self.active_motion_threshold,
            pad_frames=self.active_trim_pad_frames,
            tail_seconds=self.active_trim_tail_seconds,
        )

    def as_legacy_array(self) -> np.ndarray:
        padded = np.zeros((1, self.legacy_max_frames, 141), dtype=np.float32)
        n = min(len(self._legacy_frames), self.legacy_max_frames)
        padded[0, :n] = np.array(self._legacy_frames, dtype=np.float32)[-n:]
        return padded

    def clear(self) -> None:
        self._v2_frames.clear()
        self._legacy_frames.clear()


@dataclass
class InferenceBackend:
    mode: str                     # "v2" | "legacy"
    model: Any
    classes: list[str]
    seq_len: int
    temperature: float
    scaler_mean: np.ndarray | None
    scaler_scale: np.ndarray | None
    metadata: dict[str, Any]
    _infer_fn: Any = None

    def __post_init__(self) -> None:
        if self._infer_fn is None and self.model is not None:
            import tensorflow as tf

            @tf.function(reduce_retracing=True)
            def _compiled(x):
                return self.model(x, training=False)

            self._infer_fn = _compiled
            f_ver = str(self.metadata.get("feature_version", FEATURE_VERSION))
            default_dim = TOTAL_FEATURE_DIM_V2 if f_ver == "2.0" else TOTAL_FEATURE_DIM
            feat_dim = int(self.metadata.get("feature_dim", default_dim if self.mode == "v2" else 141))
            dummy = np.zeros((1, self.seq_len, feat_dim), dtype=np.float32)
            _ = self._infer_fn(dummy)

    def predict_probs(self, buf: SequenceBuffer) -> dict[str, float]:
        if self.mode == "v2":
            raw_seq, pres = buf.as_v2_raw()
            f_ver = str(self.metadata.get("feature_version", FEATURE_VERSION))
            feats = extract_sequence_features(
                raw_seq, pres, seq_len=self.seq_len, feature_version=f_ver
            )
            if self.scaler_mean is not None and self.scaler_scale is not None:
                feats = ((feats - self.scaler_mean) / self.scaler_scale).astype(np.float32)
            logits = self._infer_fn(feats[None, ...]).numpy()[0]
            probs = _softmax(logits, temperature=self.temperature)
        else:
            arr = buf.as_legacy_array()
            probs = self._infer_fn(arr).numpy()[0]

        return {self.classes[i]: float(probs[i]) for i in range(min(len(self.classes), len(probs)))}


def load_inference_backend(config_path: str | Path | None = None) -> InferenceBackend:
    """Load v2/v3 model bundle if present, else fall back cleanly to legacy Keras model."""
    import keras

    cfg = load_config(config_path)
    models_cfg = cfg["models"]
    models_dir = resolve_project_path(models_cfg["dir"])

    v2_model_path = models_dir / models_cfg["model_file"]
    v2_meta_path = models_dir / models_cfg["metadata_file"]
    v2_scaler_path = models_dir / models_cfg["scaler_file"]
    v2_labels_path = models_dir / models_cfg["labels_file"]

    if v2_model_path.exists() and v2_meta_path.exists() and v2_labels_path.exists():
        meta = json.loads(v2_meta_path.read_text(encoding="utf-8"))
        model_fver = meta.get("feature_version")
        if model_fver not in SUPPORTED_FEATURE_VERSIONS:
            raise ValueError(
                f"Feature version mismatch: model has {model_fver}, code supports {SUPPORTED_FEATURE_VERSIONS}"
            )
        labels_raw = json.loads(v2_labels_path.read_text(encoding="utf-8"))
        classes = [labels_raw[str(i)] for i in range(len(labels_raw))]

        mean, scale = None, None
        if v2_scaler_path.exists():
            sc = np.load(v2_scaler_path)
            mean = sc["mean"].astype(np.float32)
            scale = sc["scale"].astype(np.float32)

        model = keras.models.load_model(v2_model_path)
        return InferenceBackend(
            mode="v2",
            model=model,
            classes=classes,
            seq_len=int(meta.get("seq_len", cfg["features"]["seq_len"])),
            temperature=float(meta.get("temperature", 1.0)),
            scaler_mean=mean,
            scaler_scale=scale,
            metadata=meta,
        )

    # Legacy fallback
    legacy_path = resolve_project_path(cfg["legacy"]["model_path"])
    if not legacy_path.exists():
        raise FileNotFoundError(
            f"Neither v2 model ({v2_model_path}) nor legacy model ({legacy_path}) exists."
        )
    model = keras.models.load_model(legacy_path)
    return InferenceBackend(
        mode="legacy",
        model=model,
        classes=list(LEGACY_ACTIONS),
        seq_len=int(cfg["legacy"]["max_frames"]),
        temperature=1.0,
        scaler_mean=None,
        scaler_scale=None,
        metadata={
            "mode": "legacy",
            "feature_version": "legacy_141_lh_pose_rh",
            "num_classes": len(LEGACY_ACTIONS),
        },
    )
