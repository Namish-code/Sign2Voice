"""
Stage-by-stage latency benchmark for Sign2Voice (adapted from serbot).

Measures JPEG decode, CLAHE, MediaPipe Holistic extraction, feature extraction,
model inference, and IntentEngine update on synthetic or real camera frames.

Usage:
    python scripts/benchmark.py --frames 40
    python scripts/benchmark.py --image path/to/frame.jpg --frames 40
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sign2voice.config_loader import load_config
from src.sign2voice.image_processing import maybe_apply_clahe
from src.sign2voice.inference_engine import SequenceBuffer, load_inference_backend
from src.sign2voice.intent_engine import IntentEngine
from src.sign2voice.landmark_extractor import HolisticTracker, decode_binary_frame


def summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    n = len(ordered)
    return {
        "mean": round(statistics.fmean(ordered), 2),
        "p50": round(ordered[n // 2], 2),
        "p95": round(ordered[min(n - 1, int(n * 0.95))], 2),
        "n": n,
    }


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    return res, (time.perf_counter() - t0) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Sign2Voice inference pipeline stages.")
    parser.add_argument("--frames", type=int, default=40, help="Number of frames to benchmark")
    parser.add_argument("--image", type=Path, default=None, help="Optional JPEG/PNG image path")
    args = parser.parse_args()

    cfg = load_config()
    srv = cfg["server"]
    mp_cfg = cfg["mediapipe"]
    feat_cfg = cfg["features"]
    ie_cfg = cfg["intent_engine"]

    if args.image and args.image.exists():
        img = cv2.imread(str(args.image))
    else:
        img = np.full((srv["capture_height"], srv["capture_width"], 3), 100, dtype=np.uint8)
        cv2.circle(img, (240, 180), 40, (200, 180, 160), -1)

    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(srv["jpeg_quality"] * 100)])
    if not ok:
        raise RuntimeError("Failed to encode test JPEG")
    jpeg_bytes = enc.tobytes()

    tracker = HolisticTracker(
        model_complexity=mp_cfg["model_complexity"],
        min_detection_confidence=mp_cfg["min_detection_confidence"],
        min_tracking_confidence=mp_cfg["min_tracking_confidence"],
    )
    backend = load_inference_backend()
    buf = SequenceBuffer(
        window_seconds=feat_cfg["window_seconds"],
        min_window_frames=feat_cfg["min_window_frames"],
        legacy_maxlen=cfg["legacy"]["sequence_length"],
        legacy_min_ready=cfg["legacy"]["min_ready_frames"],
        legacy_max_frames=cfg["legacy"]["max_frames"],
        active_trim_enabled=feat_cfg.get("active_trim_enabled", True),
        active_motion_threshold=feat_cfg.get("active_motion_threshold", 0.020),
        active_trim_pad_frames=feat_cfg.get("active_trim_pad_frames", 2),
        active_trim_tail_seconds=feat_cfg.get("active_trim_tail_seconds", 0.50),
    )
    engine = IntentEngine(
        ema_alpha=ie_cfg["ema_alpha"],
        min_conf=ie_cfg["min_conf"],
        margin_threshold=ie_cfg["margin_threshold"],
        hold_seconds=ie_cfg["hold_seconds"],
        cooldown_seconds=ie_cfg["cooldown_seconds"],
        neutral_reset_seconds=ie_cfg["neutral_reset_seconds"],
        max_dropped_frames=ie_cfg["max_dropped_frames"],
        max_dropped_seconds=ie_cfg["max_dropped_seconds"],
        neutral_label=ie_cfg["neutral_label"],
    )

    stages: dict[str, list[float]] = {
        "decode": [],
        "clahe": [],
        "mediapipe": [],
        "model": [],
        "intent": [],
        "total": [],
    }

    try:
        for i in range(args.frames + 5):
            t_start = time.perf_counter()
            frame, dt_dec = timed(decode_binary_frame, jpeg_bytes)
            (frame_c, _, _), dt_clahe = timed(
                maybe_apply_clahe,
                frame,
                srv["clahe_brightness_threshold"],
                srv["clahe_clip_limit"],
                tuple(srv["clahe_tile_grid_size"]),
            )
            lm, dt_mp = timed(tracker.extract, frame_c)
            buf.push(lm, timestamp=time.time() + i * 0.033)

            dt_model = 0.0
            dt_intent = 0.0
            if buf.is_ready(backend.mode):
                probs, dt_model = timed(backend.predict_probs, buf)
                _, dt_intent = timed(engine.update, probs, True, time.time() + i * 0.033)
            dt_total = (time.perf_counter() - t_start) * 1000.0

            # Skip first 5 warmup frames
            if i >= 5:
                stages["decode"].append(dt_dec)
                stages["clahe"].append(dt_clahe)
                stages["mediapipe"].append(dt_mp)
                if dt_model > 0:
                    stages["model"].append(dt_model)
                if dt_intent > 0:
                    stages["intent"].append(dt_intent)
                stages["total"].append(dt_total)
    finally:
        tracker.close()

    print(f"\nBenchmark ({backend.mode} mode, {args.frames} frames):")
    print(f"{'stage':<12}{'mean ms':>10}{'p50 ms':>10}{'p95 ms':>10}{'n':>6}")
    for name, vals in stages.items():
        if not vals:
            continue
        s = summary(vals)
        print(f"{name:<12}{s['mean']:>10.2f}{s['p50']:>10.2f}{s['p95']:>10.2f}{s['n']:>6}")

    total_mean = summary(stages["total"])["mean"]
    sustained_fps = 1000.0 / max(total_mean, 1e-3)
    print(f"\nEstimated sustained pipeline FPS: {sustained_fps:.1f} fps")


if __name__ == "__main__":
    main()
