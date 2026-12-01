"""
Sequence buffering + model inference engine for the 262-class Sign2Voice model.
"""
from collections import deque
import numpy as np
from keras.models import load_model

from config import MODEL_PATH, ACTIONS, SEQUENCE_LENGTH, MODEL_MAX_FRAMES, NUM_FEATURES

print(f"Loading model from {MODEL_PATH}...")
_model = load_model(MODEL_PATH)
print("Model loaded successfully.")


class SequenceBuffer:
    """
    Rolling window of the last SEQUENCE_LENGTH (30 frames, ~1s) per-frame feature vectors.
    Zero-pads to (1, 80, 141) so the model's Masking layer ignores padded frames.
    """
    def __init__(self, maxlen=SEQUENCE_LENGTH):
        self.frames = deque(maxlen=maxlen)

    def push(self, feature_vector):
        self.frames.append(feature_vector)

    def is_ready(self):
        # Ready as soon as we have at least 15 frames (~0.5s)
        return len(self.frames) >= 15

    def as_array(self):
        """Pad to (1, 80, 141) with zeros so Masking(mask_value=0.0) ignores padding."""
        padded = np.zeros((1, MODEL_MAX_FRAMES, NUM_FEATURES), dtype=np.float32)
        n = min(len(self.frames), MODEL_MAX_FRAMES)
        padded[0, :n] = np.array(self.frames, dtype=np.float32)[-n:]
        return padded

    def clear(self):
        self.frames.clear()


def predict(sequence_array):
    """
    Runs model inference on a (1, 80, 141) sequence.
    Returns (label: str, confidence: float).
    """
    probs = _model.predict(sequence_array, verbose=0)[0]
    best_idx = int(np.argmax(probs))
    confidence = float(probs[best_idx])

    if best_idx < len(ACTIONS):
        label = ACTIONS[best_idx]
    else:
        label = f"Sign_{best_idx}"

    return label, confidence
