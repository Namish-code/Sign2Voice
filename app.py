"""
Hardened Flask-SocketIO backend server for Sign2Voice.

Owns:
  - Session-isolated MediaPipe Holistic tracking (no cross-client state leakage)
  - Conditional CLAHE low-light enhancement
  - Auto-selected v2 (Feature Set 2.0) or legacy inference backend
  - 6-layer temporal IntentEngine debouncing
  - Lock-step frame_processed acknowledgments + /health, /config, /latest endpoints
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO, emit

from src.sign2voice.config_loader import load_config, resolve_project_path
from src.sign2voice.image_processing import maybe_apply_clahe
from src.sign2voice.inference_engine import SequenceBuffer, load_inference_backend
from src.sign2voice.intent_engine import IntentEngine
from src.sign2voice.landmark_extractor import (
    HolisticTracker,
    decode_base64_frame,
    decode_binary_frame,
)

cfg = load_config()
srv_cfg = cfg["server"]
mp_cfg = cfg["mediapipe"]
feat_cfg = cfg["features"]
ie_cfg = cfg["intent_engine"]
leg_cfg = cfg["legacy"]

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SIGN2VOICE_SECRET_KEY") or os.urandom(24).hex()
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@app.after_request
def _disable_browser_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response
socketio = SocketIO(
    app,
    cors_allowed_origins=srv_cfg.get(
        "cors_allowed_origins",
        ["http://127.0.0.1:5000", "http://localhost:5000"],
    ),
    async_mode="threading",
)

backend = load_inference_backend()
print(f"[startup] Loaded Sign2Voice inference backend in '{backend.mode}' mode ({len(backend.classes)} classes)")

# Per-client session state keyed by Socket.IO session ID (request.sid)
_sessions: dict[str, dict[str, Any]] = {}
_latest_result: dict[str, Any] = {
    "mode": backend.mode,
    "status": "idle",
}


def _create_session() -> dict[str, Any]:
    return {
        "tracker": HolisticTracker(
            model_complexity=mp_cfg["model_complexity"],
            min_detection_confidence=mp_cfg["min_detection_confidence"],
            min_tracking_confidence=mp_cfg["min_tracking_confidence"],
        ),
        "buffer": SequenceBuffer(
            window_seconds=feat_cfg["window_seconds"],
            min_window_frames=feat_cfg["min_window_frames"],
            legacy_maxlen=leg_cfg["sequence_length"],
            legacy_min_ready=leg_cfg["min_ready_frames"],
            legacy_max_frames=leg_cfg["max_frames"],
            active_trim_enabled=feat_cfg.get("active_trim_enabled", True),
            active_motion_threshold=feat_cfg.get("active_motion_threshold", 0.020),
            active_trim_pad_frames=feat_cfg.get("active_trim_pad_frames", 2),
            active_trim_tail_seconds=feat_cfg.get("active_trim_tail_seconds", 0.50),
        ),
        "intent": IntentEngine(
            ema_alpha=ie_cfg["ema_alpha"],
            min_conf=max(float(ie_cfg["min_conf"]), float(backend.metadata.get("recommended_min_conf", 0.0))),
            margin_threshold=ie_cfg["margin_threshold"],
            hold_seconds=ie_cfg["hold_seconds"],
            cooldown_seconds=ie_cfg["cooldown_seconds"],
            neutral_reset_seconds=ie_cfg["neutral_reset_seconds"],
            max_dropped_frames=ie_cfg["max_dropped_frames"],
            max_dropped_seconds=ie_cfg["max_dropped_seconds"],
            neutral_label=ie_cfg["neutral_label"],
        ),
    }


def _get_session(sid: str) -> dict[str, Any]:
    if sid not in _sessions:
        _sessions[sid] = _create_session()
    return _sessions[sid]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "mode": backend.mode,
        "feature_version": backend.metadata.get("feature_version"),
        "num_classes": len(backend.classes),
        "active_sessions": len(_sessions),
    })


@app.route("/config")
def get_config():
    return jsonify({
        "mode": backend.mode,
        "num_classes": len(backend.classes),
        "client": {
            "target_fps": srv_cfg["target_fps"],
            "capture_width": srv_cfg["capture_width"],
            "capture_height": srv_cfg["capture_height"],
            "jpeg_quality": srv_cfg["jpeg_quality"],
            "ack_timeout_ms": srv_cfg["ack_timeout_ms"],
            "low_light_luma_threshold": srv_cfg["low_light_luma_threshold"],
        },
        "intent_engine": {
            "min_conf": backend.metadata.get("recommended_min_conf", ie_cfg["min_conf"]),
            "margin_threshold": ie_cfg["margin_threshold"],
            "hold_seconds": ie_cfg["hold_seconds"],
            "cooldown_seconds": ie_cfg["cooldown_seconds"],
        },
    })


@app.route("/latest")
def get_latest():
    return jsonify(_latest_result)


@app.route("/references")
def get_references():
    ref_path = resolve_project_path(cfg["models"]["dir"]) / "sign_references.json"
    if not ref_path.exists():
        return jsonify({})
    try:
        return jsonify(json.loads(ref_path.read_text(encoding="utf-8")))
    except Exception:
        return jsonify({})


@socketio.on("connect")
def handle_connect():
    _get_session(request.sid)
    emit("server_info", {"mode": backend.mode, "num_classes": len(backend.classes)})
    print(f"[connect] Client {request.sid} connected")


@socketio.on("disconnect")
def handle_disconnect():
    session = _sessions.pop(request.sid, None)
    if session is not None:
        session["tracker"].close()
    print(f"[disconnect] Client {request.sid} disconnected")


@socketio.on("video_frame")
def handle_video_frame(payload):
    t0 = time.perf_counter()
    session = _get_session(request.sid)

    if isinstance(payload, (bytes, bytearray)):
        frame = decode_binary_frame(bytes(payload))
    elif isinstance(payload, dict):
        frame = decode_base64_frame(payload.get("image", ""))
    else:
        frame = None

    if frame is None:
        emit("frame_processed", {"ok": False, "latency_ms": 0.0})
        return

    # 1. Conditional CLAHE enhancement in low lighting
    frame, brightness, clahe_applied = maybe_apply_clahe(
        frame,
        brightness_threshold=srv_cfg["clahe_brightness_threshold"],
        clip_limit=srv_cfg["clahe_clip_limit"],
        tile_grid_size=tuple(srv_cfg["clahe_tile_grid_size"]),
    )

    # 2. Extract MediaPipe Holistic landmarks (session-isolated)
    lm = session["tracker"].extract(frame)
    emit("landmarks", lm.draw_data)

    now = time.time()
    buf: SequenceBuffer = session["buffer"]
    buf.push(lm, timestamp=now)

    if not buf.is_ready(backend.mode):
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        emit("frame_processed", {
            "ok": True,
            "ready": False,
            "latency_ms": latency_ms,
            "brightness": round(brightness, 1),
            "clahe": clahe_applied,
        })
        return

    # 3. Skip expensive model call when no hands were detected in the window (v2)
    if backend.mode == "v2" and not buf.window_has_hands():
        probs = None
        has_hands = False
    else:
        probs = backend.predict_probs(buf)
        has_hands = lm.has_hands

    # 4. 6-layer temporal IntentEngine
    res = session["intent"].update(probs, has_hands=has_hands, timestamp=now)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    preview_payload = {
        "text": res.label,
        "confidence": res.confidence,
        "margin": res.margin,
        "hold_progress": res.hold_progress,
        "top3": res.top3,
        "reason": res.reason,
        "latency_ms": latency_ms,
    }
    emit("gesture_preview", preview_payload)

    _latest_result.update({
        "mode": backend.mode,
        "status": "active",
        "label": res.label,
        "confidence": round(res.confidence, 4),
        "margin": round(res.margin, 4),
        "hold_progress": round(res.hold_progress, 3),
        "sentence": res.sentence,
        "latency_ms": latency_ms,
        "brightness": round(brightness, 1),
        "clahe": clahe_applied,
        "reason": res.reason,
    })

    if res.event == "word_committed" and res.committed_label:
        print(
            f"[committed] '{res.committed_label}' (conf={res.committed_confidence:.2f}, "
            f"margin={res.margin:.2f}) -> '{res.sentence}'"
        )
        emit("gesture_prediction", {
            "text": res.committed_label,
            "confidence": res.committed_confidence,
            "sentence": res.sentence,
        })
        emit("sentence_update", {"sentence": res.sentence})

    emit("frame_processed", {
        "ok": True,
        "ready": True,
        "latency_ms": latency_ms,
        "brightness": round(brightness, 1),
        "clahe": clahe_applied,
    })


@socketio.on("reset_sentence")
def handle_reset(_payload=None):
    session = _get_session(request.sid)
    session["intent"].reset_sentence()
    session["buffer"].clear()
    emit("sentence_update", {"sentence": ""})


@socketio.on("undo_last_word")
def handle_undo(_payload=None):
    session = _get_session(request.sid)
    updated = session["intent"].undo_last_word()
    emit("sentence_update", {"sentence": updated})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sign2Voice Flask-SocketIO server (localhost-only).")
    parser.add_argument("--port", type=int, default=int(srv_cfg["port"]), help="Local port number")
    args = parser.parse_args()

    host = "127.0.0.1"
    run_kwargs: dict[str, Any] = {
        "host": host,
        "port": args.port,
        "debug": bool(srv_cfg["debug"]),
        "allow_unsafe_werkzeug": True,
    }
    print(f"Starting Sign2Voice localhost-only server on http://{host}:{args.port} (mode={backend.mode})")

    socketio.run(app, **run_kwargs)


if __name__ == "__main__":
    main()
