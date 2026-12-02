"""
End-to-end training pipeline for Sign2Voice (Feature Set 2.0).

Usage:
    python -m src.sign2voice.train --keypoints-dir "/content/drive/MyDrive/InHouse Dataset/archive/keypoints"
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import keras
import numpy as np
from scipy.optimize import minimize_scalar

from src.sign2voice.augmentation import augment_sequence
from src.sign2voice.config_loader import load_config, resolve_project_path
from src.sign2voice.dataset import (
    ClipSample,
    load_parquet_dataset,
    load_webcam_npz_clips,
    split_dataset,
    synthesize_neutral_clips,
)
from src.sign2voice.evaluate import (
    evaluate_predictions,
    simulate_temporal_stream,
    softmax,
)
from src.sign2voice.features import (
    FEATURE_VERSION,
    NUM_HAND_PTS,
    NUM_POSE_PTS,
    TOTAL_FEATURE_DIM,
    TOTAL_RAW_PTS,
    extract_sequence_features,
    resample_sequence,
)
from src.sign2voice.models import (
    build_bigru_baseline,
    build_conv_bigru_attention,
    build_convformer,
)


def _reference_clip_score(sample: ClipSample) -> float:
    """Score clip visual clarity for Sign Guide UI playback (higher = fewer dropped hand frames)."""
    pres = sample.presence
    n = max(1, len(pres))
    pose_ratio = float(np.mean(pres[:, 0] > 0.5))
    hand_present = (pres[:, 1] > 0.5) | (pres[:, 2] > 0.5)
    hand_ratio = float(np.mean(hand_present))

    # Measure longest consecutive hand dropout between first and last visible hand
    idx = np.flatnonzero(hand_present)
    max_gap = 0
    if len(idx) >= 2:
        cur_gap = 0
        for flag in hand_present[int(idx[0]):int(idx[-1]) + 1]:
            if flag:
                cur_gap = 0
            else:
                cur_gap += 1
                if cur_gap > max_gap:
                    max_gap = cur_gap
    else:
        max_gap = n

    gap_penalty = max_gap / n
    len_bonus = 0.15 if 20 <= n <= 100 else 0.0
    source_bonus = 0.25 if sample.source == "parquet" else 0.0
    return (2.0 * hand_ratio) + (0.5 * pose_ratio) - (2.5 * gap_penalty) + len_bonus + source_bonus


def _export_sign_references(
    samples: list[ClipSample],
    neutral_label: str = "NEUTRAL",
    ref_frames: int = 24,
) -> dict[str, list[dict[str, Any]]]:
    """Save the cleanest compact 2D skeleton clip per sign for UI Sign Guide playback."""
    refs: dict[str, list[dict[str, Any]]] = {}
    best_by_label: dict[str, tuple[float, ClipSample]] = {}
    for s in samples:
        if s.label == neutral_label or s.source not in ("parquet", "webcam"):
            continue
        score = _reference_clip_score(s)
        prev = best_by_label.get(s.label)
        if prev is None or score > prev[0]:
            best_by_label[s.label] = (score, s)

    for lbl in sorted(best_by_label):
        _, s = best_by_label[lbl]
        seq, pres = resample_sequence(s.raw_seq, s.presence, target_len=ref_frames)
        frames_out: list[dict[str, Any]] = []
        for t in range(ref_frames):
            # First 5 pose points match frontend POSE_CONNECTIONS: nose, L/R shoulders, L/R elbows
            pose_2d = (
                [[round(float(seq[t, i, 0]), 3), round(float(seq[t, i, 1]), 3)] for i in range(5)]
                if pres[t, 0] > 0.5
                else []
            )
            lh_start = NUM_POSE_PTS
            lh_2d = (
                [[round(float(seq[t, lh_start + i, 0]), 3), round(float(seq[t, lh_start + i, 1]), 3)] for i in range(NUM_HAND_PTS)]
                if pres[t, 1] > 0.5
                else []
            )
            rh_start = NUM_POSE_PTS + NUM_HAND_PTS
            rh_2d = (
                [[round(float(seq[t, rh_start + i, 0]), 3), round(float(seq[t, rh_start + i, 1]), 3)] for i in range(NUM_HAND_PTS)]
                if pres[t, 2] > 0.5
                else []
            )
            frames_out.append({"pose": pose_2d, "left_hand": lh_2d, "right_hand": rh_2d})
        refs[lbl] = frames_out
    return refs


def _extract_split_features(
    samples: list[ClipSample],
    seq_len: int,
    label_to_idx: dict[str, int],
    rng: np.random.Generator | None = None,
    augment_copies: int = 0,
    neutral_label: str = "NEUTRAL",
) -> tuple[np.ndarray, np.ndarray]:
    x_list: list[np.ndarray] = []
    y_list: list[int] = []

    for s in samples:
        y_id = label_to_idx[s.label]
        x_list.append(extract_sequence_features(s.raw_seq, s.presence, seq_len=seq_len))
        y_list.append(y_id)

        if rng is not None and augment_copies > 0 and s.label != neutral_label:
            for _ in range(augment_copies):
                aug_seq, aug_pres = augment_sequence(s.raw_seq, s.presence, rng=rng)
                x_list.append(extract_sequence_features(aug_seq, aug_pres, seq_len=seq_len))
                y_list.append(y_id)

    return np.stack(x_list).astype(np.float32), np.array(y_list, dtype=np.int64)


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Optimize scalar temperature T > 0 on validation NLL."""
    def nll(temp: float) -> float:
        probs = softmax(val_logits, temperature=temp)
        p_true = np.clip(probs[np.arange(len(val_y)), val_y], 1e-7, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded")
    return round(float(res.x), 4)


def sweep_confidence_threshold(
    val_probs: np.ndarray,
    val_y: np.ndarray,
    classes: list[str],
    neutral_label: str = "NEUTRAL",
) -> dict[str, Any]:
    """Find best min_conf on validation set balancing active macro-F1 and neutral rejection."""
    pred_idx = np.argmax(val_probs, axis=1)
    conf = np.max(val_probs, axis=1)
    neutral_idx = classes.index(neutral_label) if neutral_label in classes else -1

    best = {"min_conf": 0.55, "score": -1.0}
    for th in np.arange(0.35, 0.86, 0.05):
        th_f = round(float(th), 2)
        eff_pred = np.where(conf >= th_f, pred_idx, neutral_idx if neutral_idx >= 0 else -1)
        active_mask = val_y != neutral_idx
        active_acc = float(np.mean(eff_pred[active_mask] == val_y[active_mask])) if np.any(active_mask) else 0.0
        if neutral_idx >= 0 and np.any(~active_mask):
            neutral_rej = float(np.mean(eff_pred[~active_mask] == neutral_idx))
            score = 0.7 * active_acc + 0.3 * neutral_rej
        else:
            score = active_acc
        if score > best["score"]:
            best = {"min_conf": th_f, "score": round(score, 4)}
    return best


def run_training(
    keypoints_dir: str | Path,
    webcam_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    vocab_mode: str | None = None,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    from sklearn.metrics import f1_score
    from sklearn.utils.class_weight import compute_class_weight

    cfg = load_config(config_path)
    feat_cfg = cfg["features"]
    vocab_cfg = cfg["vocabulary"]
    train_cfg = cfg["training"]
    models_cfg = cfg["models"]

    seed = int(train_cfg["seed"])
    rng = np.random.default_rng(seed)
    keras.utils.set_random_seed(seed)

    mode = vocab_mode or vocab_cfg["mode"]
    neutral_label = vocab_cfg["neutral_label"]
    allowed = set(vocab_cfg["core_classes"]) if mode == "core" else None

    print(f"[dataset] Loading Parquet clips from {keypoints_dir} (mode={mode})...")
    samples = load_parquet_dataset(keypoints_dir, allowed_classes=allowed)
    if not samples:
        raise RuntimeError(f"No valid .parquet clips found in {keypoints_dir} for mode={mode}")

    if webcam_dir:
        neutral_only = not bool(train_cfg.get("use_webcam_active_signs", False))
        webcam_clips = load_webcam_npz_clips(
            webcam_dir,
            allowed_classes=allowed,
            neutral_label=neutral_label,
            neutral_only=neutral_only,
        )
        print(f"[dataset] Added {len(webcam_clips)} webcam clips (neutral_only={neutral_only}) from {webcam_dir}")
        samples.extend(webcam_clips)

    existing_neutral = sum(1 for s in samples if s.label == neutral_label)
    synth_needed = max(0, int(train_cfg.get("neutral_synth_count", 120)) - existing_neutral)
    if synth_needed > 0:
        active_only = [s for s in samples if s.label != neutral_label]
        synth = synthesize_neutral_clips(active_only, count=synth_needed, neutral_label=neutral_label, seed=seed)
        samples.extend(synth)
        print(f"[dataset] Synthesized {len(synth)} NEUTRAL clips (total clips: {len(samples)})")

    classes = sorted({s.label for s in samples})
    label_to_idx = {c: i for i, c in enumerate(classes)}
    num_classes = len(classes)
    print(f"[dataset] Classes ({num_classes}): {classes[:10]}{'...' if num_classes > 10 else ''}")

    splits = split_dataset(samples, split_ratios=tuple(train_cfg["split_ratios"]), seed=seed)
    print(
        f"[split] train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )

    seq_len = int(feat_cfg["seq_len"])
    aug_copies = int(train_cfg.get("augment_copies", 4))

    X_tr, y_tr = _extract_split_features(
        splits["train"], seq_len, label_to_idx, rng=rng, augment_copies=aug_copies, neutral_label=neutral_label
    )
    X_val, y_val = _extract_split_features(splits["val"], seq_len, label_to_idx)
    X_te, y_te = _extract_split_features(splits["test"], seq_len, label_to_idx)

    # Fit StandardScaler ONLY on training frames
    flat_tr = X_tr.reshape(-1, TOTAL_FEATURE_DIM)
    mean = flat_tr.mean(axis=0).astype(np.float32)
    scale = flat_tr.std(axis=0).astype(np.float32)
    scale = np.where(scale < 1e-5, 1.0, scale).astype(np.float32)

    def scale_seq(arr: np.ndarray) -> np.ndarray:
        return ((arr - mean) / scale).astype(np.float32)

    X_tr_s = scale_seq(X_tr)
    X_val_s = scale_seq(X_val)
    X_te_s = scale_seq(X_te)

    # Class weights for balanced optimization
    cw_arr = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_tr)
    class_weight = {i: float(w) for i, w in enumerate(cw_arr)}

    # One-hot targets for CategoricalCrossentropy with label smoothing
    y_tr_oh = keras.utils.to_categorical(y_tr, num_classes=num_classes)
    y_val_oh = keras.utils.to_categorical(y_val, num_classes=num_classes)

    epochs = int(epochs_override or train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    patience = int(train_cfg["early_stop_patience"])
    lr = float(train_cfg["learning_rate"])
    wd = float(train_cfg["weight_decay"])
    label_smooth = float(train_cfg["label_smoothing"])

    all_builders = {
        "ConvBiGRUAttention": lambda: build_conv_bigru_attention(seq_len, TOTAL_FEATURE_DIM, num_classes),
        "ConvFormer": lambda: build_convformer(seq_len, TOTAL_FEATURE_DIM, num_classes),
        "BiGRUBaseline": lambda: build_bigru_baseline(seq_len, TOTAL_FEATURE_DIM, num_classes),
    }
    wanted = train_cfg.get("model_candidates", ["ConvBiGRUAttention", "ConvFormer"])
    candidates = {name: all_builders[name]() for name in wanted if name in all_builders}
    if not candidates:
        candidates = {"ConvBiGRUAttention": all_builders["ConvBiGRUAttention"]()}

    lr_schedule_mode = str(train_cfg.get("lr_schedule", "cosine")).lower()
    warmup_epochs = max(1, int(train_cfg.get("warmup_epochs", 6)))

    def _cosine_lr_fn(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(lr * (epoch + 1) / warmup_epochs)
        progress = min(1.0, (epoch - warmup_epochs) / max(1, epochs - warmup_epochs))
        min_lr = 1e-5
        return float(min_lr + 0.5 * (lr - min_lr) * (1.0 + np.cos(np.pi * progress)))

    models_dir = resolve_project_path(models_cfg["dir"])
    reports_dir = resolve_project_path("reports")
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    best_name = None
    best_val_f1 = -1.0
    best_model = None

    for name, model in candidates.items():
        t0 = time.time()
        ckpt_path = models_dir / f"_ckpt_{name}.keras"
        model.compile(
            optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=wd),
            loss=keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=label_smooth),
            metrics=["accuracy"],
        )
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(ckpt_path), monitor="val_loss", save_best_only=True
            ),
        ]
        if lr_schedule_mode == "cosine":
            callbacks.append(keras.callbacks.LearningRateScheduler(_cosine_lr_fn, verbose=0))
        else:
            callbacks.append(
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=max(4, patience // 3), min_lr=1e-5, verbose=1
                )
            )
        print(f"\n[train] Training {name} on {len(X_tr_s)} sequences ({num_classes} classes)...")
        hist = model.fit(
            X_tr_s,
            y_tr_oh,
            validation_data=(X_val_s, y_val_oh),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1,
        )
        if ckpt_path.exists():
            model = keras.models.load_model(ckpt_path)
            ckpt_path.unlink(missing_ok=True)

        val_logits = model.predict(X_val_s, verbose=0)
        val_pred = np.argmax(val_logits, axis=1)
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        val_acc = float(np.mean(val_pred == y_val))
        results[name] = {
            "val_macro_f1": round(val_f1, 4),
            "val_accuracy": round(val_acc, 4),
            "epochs_run": len(hist.history["loss"]),
            "train_seconds": round(time.time() - t0, 1),
        }
        print(f"[val] {name}: macro_f1={val_f1:.4f}, acc={val_acc:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_name = name
            best_model = model

    assert best_model is not None and best_name is not None
    print(f"\n[champion] Selected {best_name} (val_macro_f1={best_val_f1:.4f})")

    # Calibrate temperature and sweep confidence on val split
    val_logits = best_model.predict(X_val_s, verbose=0)
    temperature = fit_temperature(val_logits, y_val)
    val_probs = softmax(val_logits, temperature=temperature)
    conf_sweep = sweep_confidence_threshold(val_probs, y_val, classes, neutral_label=neutral_label)
    print(f"[calibration] Temperature T={temperature}, recommended min_conf={conf_sweep['min_conf']}")

    # Evaluate ONCE on untouched test split
    test_logits = best_model.predict(X_te_s, verbose=0)
    test_probs = softmax(test_logits, temperature=temperature)
    test_metrics, cm_report = evaluate_predictions(y_te, test_probs, classes)

    intent_cfg = dict(cfg["intent_engine"])
    intent_cfg["min_conf"] = conf_sweep["min_conf"]
    temporal_metrics = simulate_temporal_stream(y_te, test_probs, classes, intent_cfg)

    # Save artifacts
    model_out = models_dir / models_cfg["model_file"]
    scaler_out = models_dir / models_cfg["scaler_file"]
    labels_out = models_dir / models_cfg["labels_file"]
    meta_out = models_dir / models_cfg["metadata_file"]

    best_model.save(model_out)
    np.savez(scaler_out, mean=mean, scale=scale)
    labels_out.write_text(json.dumps({str(i): c for i, c in enumerate(classes)}, indent=2), encoding="utf-8")
    refs = _export_sign_references(samples, neutral_label=neutral_label)
    (models_dir / "sign_references.json").write_text(json.dumps(refs), encoding="utf-8")

    metadata = {
        "feature_version": FEATURE_VERSION,
        "feature_dim": TOTAL_FEATURE_DIM,
        "seq_len": seq_len,
        "vocab_mode": mode,
        "num_classes": num_classes,
        "classes": classes,
        "champion_model": best_name,
        "temperature": temperature,
        "recommended_min_conf": conf_sweep["min_conf"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
    }
    meta_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    eval_report = {
        **metadata,
        "candidates": results,
        "data_counts": {
            "raw_train": len(splits["train"]),
            "augmented_train": len(X_tr_s),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
        },
        "test_metrics": test_metrics,
        "temporal_simulation": temporal_metrics,
    }
    (reports_dir / "evaluation_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    (reports_dir / "confusion_matrix.json").write_text(json.dumps(cm_report, indent=2), encoding="utf-8")

    print(
        f"\n[test] Top-1 Acc={test_metrics['top1_accuracy']}, Top-5 Acc={test_metrics['top5_accuracy']}, "
        f"Macro-F1={test_metrics['macro_f1']}, ECE={test_metrics['expected_calibration_error']}"
    )
    print(
        f"[temporal] Commit Correct={temporal_metrics['active_commit_correct_rate']}, "
        f"False Triggers/min={temporal_metrics['false_triggers_per_minute']}"
    )
    return eval_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sign2Voice sequence model (v2).")
    parser.add_argument("--keypoints-dir", required=True, help="Path to InHouse Dataset/archive/keypoints")
    parser.add_argument("--webcam-dir", default=None, help="Optional folder of webcam .npz clips")
    parser.add_argument("--config", default=None, help="Optional path to sign2voice.yaml")
    parser.add_argument("--vocab-mode", choices=("core", "all"), default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    run_training(
        keypoints_dir=args.keypoints_dir,
        webcam_dir=args.webcam_dir,
        config_path=args.config,
        vocab_mode=args.vocab_mode,
        epochs_override=args.epochs,
    )


if __name__ == "__main__":
    main()
