import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Ensure Keras can write/read config cleanly inside sandboxed environments
os.environ.setdefault("KERAS_HOME", tempfile.gettempdir())

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import keras

from src.sign2voice.dataset import ClipSample
from src.sign2voice.features import TOTAL_FEATURE_DIM
from src.sign2voice.inference_engine import SequenceBuffer
from src.sign2voice.landmark_extractor import FrameLandmarks
from src.sign2voice.models import build_bigru_baseline, build_conv_bigru_attention, build_convformer
from src.sign2voice.train import _export_sign_references


def _dummy_lm(has_hands=True):
    raw = np.random.default_rng(1).uniform(0.2, 0.8, size=(49, 3)).astype(np.float32)
    pres = np.array([1.0, 1.0 if has_hands else 0.0, 0.0], dtype=np.float32)
    leg = np.zeros(141, dtype=np.float32)
    return FrameLandmarks(raw_49x3=raw, presence_3=pres, legacy_141=leg, has_hands=has_hands, draw_data={})


def _make_lm_at(wrist_x: float, has_hand: bool = True) -> FrameLandmarks:
    raw = np.zeros((49, 3), dtype=np.float32)
    # Shoulders at x=0.3 and x=0.7 (shoulder width = 0.4)
    raw[1] = [0.3, 0.4, 0.0]
    raw[2] = [0.7, 0.4, 0.0]
    if has_hand:
        raw[7:28, 0] = wrist_x
        raw[7:28, 1] = 0.5
    pres = np.array([1.0, 1.0 if has_hand else 0.0, 0.0], dtype=np.float32)
    leg = np.zeros(141, dtype=np.float32)
    return FrameLandmarks(raw_49x3=raw, presence_3=pres, legacy_141=leg, has_hands=has_hand, draw_data={})


class TestInferenceAndModels(unittest.TestCase):
    def test_sequence_buffer_window_and_readiness(self):
        buf = SequenceBuffer(window_seconds=1.0, min_window_frames=5, legacy_maxlen=10, legacy_min_ready=4)
        for i in range(4):
            buf.push(_dummy_lm(has_hands=True), timestamp=10.0 + i * 0.1)
        self.assertFalse(buf.is_ready("v2"))
        self.assertTrue(buf.is_ready("legacy"))

        buf.push(_dummy_lm(has_hands=True), timestamp=10.4)
        self.assertTrue(buf.is_ready("v2"))
        self.assertTrue(buf.window_has_hands())

        # Old frames (> 1.0s) are pruned as new frames arrive
        for i in range(6):
            buf.push(_dummy_lm(has_hands=False), timestamp=12.0 + i * 0.1)
        self.assertFalse(buf.window_has_hands())

    def test_active_motion_trimming_strips_idle_edges_and_preserves_neutral(self):
        buf = SequenceBuffer(
            window_seconds=2.4,
            min_window_frames=12,
            active_trim_enabled=True,
            active_motion_threshold=0.020,
            active_trim_pad_frames=2,
            active_trim_tail_seconds=0.30,
        )
        t = 100.0
        dt = 0.04  # 25 fps
        # 1) 8 empty-hand frames + 12 motionless resting frames + 15 active wave frames + 18 trailing idle frames
        for _ in range(8):
            buf.push(_make_lm_at(0.4, has_hand=False), timestamp=t)
            t += dt
        for _ in range(12):
            buf.push(_make_lm_at(0.4, has_hand=True), timestamp=t)
            t += dt
        for i in range(15):
            buf.push(_make_lm_at(0.4 + 0.03 * i, has_hand=True), timestamp=t)
            t += dt
        for _ in range(18):
            buf.push(_make_lm_at(0.82, has_hand=True), timestamp=t)
            t += dt

        raw_untrimmed, _ = buf.as_v2_raw(trim_active=False)
        raw_trimmed, _ = buf.as_v2_raw(trim_active=True)
        # Trimmed window should drop leading empty/idle frames and excess (>0.3s) tail rest
        self.assertEqual(len(raw_untrimmed), 53)
        self.assertGreaterEqual(len(raw_trimmed), 12)
        self.assertLess(len(raw_trimmed), 30)

        # 2) Motionless NEUTRAL hand-present sequence must remain intact
        neutral_buf = SequenceBuffer(window_seconds=2.4, min_window_frames=12, active_trim_enabled=True)
        for i in range(25):
            neutral_buf.push(_make_lm_at(0.4, has_hand=True), timestamp=200.0 + i * 0.04)
        raw_neutral, _ = neutral_buf.as_v2_raw()
        self.assertEqual(len(raw_neutral), 25)

    def test_export_sign_references_picks_cleanest_clip(self):
        seq_blurry = np.full((24, 49, 3), 0.5, dtype=np.float32)
        pres_blurry = np.ones((24, 3), dtype=np.float32)
        # Drop hands in frames 6..14 (9 consecutive missing frames)
        pres_blurry[6:15, 1:] = 0.0

        seq_clean = np.full((24, 49, 3), 0.3, dtype=np.float32)
        pres_clean = np.ones((24, 3), dtype=np.float32)

        samples = [
            ClipSample("hello/01_blurry", "hello", seq_blurry, pres_blurry, "parquet", "g1"),
            ClipSample("hello/02_clean", "hello", seq_clean, pres_clean, "parquet", "g2"),
        ]
        refs = _export_sign_references(samples, ref_frames=24)
        self.assertIn("hello", refs)
        # Every frame in exported reference must keep clean hands (0.3) instead of blurry gaps
        self.assertTrue(all(len(f["right_hand"]) == 21 for f in refs["hello"]))
        self.assertAlmostEqual(refs["hello"][10]["right_hand"][0][0], 0.3, places=3)

    def test_conv_bigru_attention_build_and_reload(self):
        model = build_conv_bigru_attention(seq_len=40, num_features=TOTAL_FEATURE_DIM, num_classes=6)
        x = np.random.randn(2, 40, TOTAL_FEATURE_DIM).astype(np.float32)
        y = model.predict(x, verbose=0)
        self.assertEqual(y.shape, (2, 6))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_model.keras"
            model.save(path)
            reloaded = keras.models.load_model(path)
            y2 = reloaded.predict(x, verbose=0)
            self.assertTrue(np.allclose(y, y2, atol=1e-5))

    def test_convformer_build_and_reload(self):
        model = build_convformer(seq_len=40, num_features=TOTAL_FEATURE_DIM, num_classes=6)
        x = np.random.randn(2, 40, TOTAL_FEATURE_DIM).astype(np.float32)
        y = model.predict(x, verbose=0)
        self.assertEqual(y.shape, (2, 6))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_convformer.keras"
            model.save(path)
            reloaded = keras.models.load_model(path)
            y2 = reloaded.predict(x, verbose=0)
            self.assertTrue(np.allclose(y, y2, atol=1e-5))

    def test_bigru_baseline_shape(self):
        model = build_bigru_baseline(seq_len=40, num_features=TOTAL_FEATURE_DIM, num_classes=6)
        x = np.random.randn(2, 40, TOTAL_FEATURE_DIM).astype(np.float32)
        y = model.predict(x, verbose=0)
        self.assertEqual(y.shape, (2, 6))

    def test_flask_routes_and_socketio(self):
        import app as server_app

        http_client = server_app.app.test_client()
        for route in ("/", "/health", "/config", "/latest", "/references"):
            resp = http_client.get(route)
            self.assertEqual(resp.status_code, 200, f"Route {route} failed")

        health_data = http_client.get("/health").get_json()
        self.assertEqual(health_data["status"], "ok")
        self.assertIn(health_data["mode"], ("v2", "legacy"))

        sio_client = server_app.socketio.test_client(server_app.app, flask_test_client=http_client)
        self.assertTrue(sio_client.is_connected())
        sio_client.emit("video_frame", b"not-a-valid-jpeg")
        received = sio_client.get_received()
        ack_events = [e for e in received if e["name"] == "frame_processed"]
        self.assertTrue(len(ack_events) >= 1)
        self.assertFalse(ack_events[0]["args"][0]["ok"])

        sio_client.emit("reset_sentence")
        received2 = sio_client.get_received()
        reset_events = [e for e in received2 if e["name"] == "sentence_update"]
        self.assertEqual(reset_events[-1]["args"][0]["sentence"], "")

        sio_client.emit("undo_last_word")
        received3 = sio_client.get_received()
        undo_events = [e for e in received3 if e["name"] == "sentence_update"]
        self.assertEqual(undo_events[-1]["args"][0]["sentence"], "")
        sio_client.disconnect()


if __name__ == "__main__":
    unittest.main()
