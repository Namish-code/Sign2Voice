"""
Offline and simulated-stream evaluation for Sign2Voice (adapted from serbot).

Computes:
  - Top-1 accuracy, Top-5 accuracy, Macro-F1, Weighted-F1
  - Expected Calibration Error (ECE) & multiclass Brier score
  - Per-class Precision, Recall, F1, Support
  - Top confused class pairs
  - Simulated continuous-stream false-triggers/min on NEUTRAL clips & commit rate on active signs
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.sign2voice.intent_engine import IntentEngine


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=1, keepdims=True)).astype(np.float32)


def calculate_ece(correct: np.ndarray, confidence: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if np.any(in_bin):
            ece += float(np.mean(in_bin)) * abs(float(np.mean(correct[in_bin])) - float(np.mean(confidence[in_bin])))
    return float(ece)


def multiclass_brier(y_true_idx: np.ndarray, probs: np.ndarray) -> float:
    one_hot = np.zeros_like(probs, dtype=np.float32)
    one_hot[np.arange(len(y_true_idx)), y_true_idx] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def top_k_accuracy(y_true_idx: np.ndarray, probs: np.ndarray, k: int = 5) -> float:
    if len(y_true_idx) == 0:
        return 0.0
    k_eff = min(k, probs.shape[1])
    top_k = np.argsort(probs, axis=1)[:, -k_eff:]
    hits = [int(y in row) for y, row in zip(y_true_idx, top_k)]
    return float(np.mean(hits))


def evaluate_predictions(
    y_true_idx: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute classification metrics, calibration metrics, and confusion matrix summary."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    n = len(y_true_idx)
    if n == 0:
        return {"n": 0}, {"classes": classes, "matrix": [], "top_confused_pairs": []}

    pred_idx = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    correct = (pred_idx == y_true_idx).astype(np.float32)

    all_labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(
        y_true_idx, pred_idx, labels=all_labels, zero_division=0
    )
    per_class = {
        classes[i]: {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1_score": round(float(f[i]), 4),
            "support": int(s[i]),
        }
        for i in range(len(classes))
    }

    cm = confusion_matrix(y_true_idx, pred_idx, labels=all_labels)
    confused_pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append({
                    "true": classes[i],
                    "predicted": classes[j],
                    "count": int(cm[i, j]),
                })
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    metrics = {
        "n": int(n),
        "top1_accuracy": round(float(accuracy_score(y_true_idx, pred_idx)), 4),
        "top5_accuracy": round(top_k_accuracy(y_true_idx, probs, k=5), 4),
        "macro_f1": round(float(f1_score(y_true_idx, pred_idx, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true_idx, pred_idx, average="weighted", zero_division=0)), 4),
        "expected_calibration_error": round(calculate_ece(correct, conf), 4),
        "brier_score": round(multiclass_brier(y_true_idx, probs), 4),
        "per_class": per_class,
    }
    cm_report = {
        "classes": classes,
        "matrix": cm.tolist(),
        "top_confused_pairs": confused_pairs[:25],
    }
    return metrics, cm_report


def simulate_temporal_stream(
    y_true_idx: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    intent_cfg: dict[str, Any],
    clip_seconds: float = 1.8,
    sim_fps: float = 15.0,
) -> dict[str, Any]:
    """
    Simulate feeding a continuous stream of predictions through the real IntentEngine
    to measure active-sign commit rate and NEUTRAL false triggers per minute.
    """
    neutral_label = intent_cfg.get("neutral_label", "NEUTRAL")
    n_steps = max(1, int(round(clip_seconds * sim_fps)))
    dt = 1.0 / sim_fps

    active_total = 0
    active_committed_correct = 0
    active_committed_wrong = 0
    neutral_clips = 0
    neutral_false_triggers = 0
    false_trigger_labels: dict[str, int] = {}

    for idx, prob_vec in zip(y_true_idx, probs):
        true_lbl = classes[int(idx)]
        prob_dict = {classes[c]: float(prob_vec[c]) for c in range(len(classes))}

        engine = IntentEngine(
            ema_alpha=intent_cfg.get("ema_alpha", 0.55),
            min_conf=intent_cfg.get("min_conf", 0.55),
            margin_threshold=intent_cfg.get("margin_threshold", 0.15),
            hold_seconds=intent_cfg.get("hold_seconds", 0.38),
            cooldown_seconds=intent_cfg.get("cooldown_seconds", 0.80),
            neutral_reset_seconds=intent_cfg.get("neutral_reset_seconds", 0.80),
            max_dropped_frames=intent_cfg.get("max_dropped_frames", 2),
            max_dropped_seconds=intent_cfg.get("max_dropped_seconds", 0.25),
            neutral_label=neutral_label,
        )

        committed = None
        t = 0.0
        for _ in range(n_steps):
            res = engine.update(prob_dict, has_hands=True, timestamp=t)
            if res.event == "word_committed":
                committed = res.committed_label
                break
            t += dt

        if true_lbl == neutral_label:
            neutral_clips += 1
            if committed is not None:
                neutral_false_triggers += 1
                false_trigger_labels[committed] = false_trigger_labels.get(committed, 0) + 1
        else:
            active_total += 1
            if committed == true_lbl:
                active_committed_correct += 1
            elif committed is not None:
                active_committed_wrong += 1

    neutral_minutes = (neutral_clips * clip_seconds) / 60.0
    return {
        "sim_fps": sim_fps,
        "clip_seconds": clip_seconds,
        "active_clips": active_total,
        "active_commit_correct_rate": round(active_committed_correct / max(1, active_total), 4),
        "active_commit_wrong_rate": round(active_committed_wrong / max(1, active_total), 4),
        "neutral_clips": neutral_clips,
        "neutral_minutes": round(neutral_minutes, 2),
        "false_triggers_count": neutral_false_triggers,
        "false_triggers_per_minute": round(neutral_false_triggers / max(1e-6, neutral_minutes), 3),
        "false_trigger_labels": false_trigger_labels,
    }
