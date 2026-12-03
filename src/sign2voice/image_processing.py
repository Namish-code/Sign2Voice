"""Low-light / harsh-light frame preprocessing using conditional CLAHE."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=8)
def _get_clahe(clip_limit: float, tile_grid_size: tuple[int, int]) -> cv2.CLAHE:
    return cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size))


def estimate_brightness(frame_bgr: np.ndarray) -> float:
    """Return mean 0-255 grayscale brightness of a BGR frame via 4x4 strided sampling."""
    sampled = frame_bgr[::4, ::4]
    if sampled.size == 0:
        sampled = frame_bgr
    gray = cv2.cvtColor(sampled, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def apply_clahe(
    frame_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE to the luminance (L) channel in LAB color space."""
    clahe = _get_clahe(float(clip_limit), tuple(tile_grid_size))
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def maybe_apply_clahe(
    frame_bgr: np.ndarray,
    brightness_threshold: float = 75.0,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> tuple[np.ndarray, float, bool]:
    """Apply CLAHE only when estimated frame brightness is below threshold."""
    brightness = estimate_brightness(frame_bgr)
    if brightness < brightness_threshold:
        return apply_clahe(frame_bgr, clip_limit=clip_limit, tile_grid_size=tile_grid_size), brightness, True
    return frame_bgr, brightness, False
