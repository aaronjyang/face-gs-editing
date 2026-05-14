"""Makeup atlas utilities for higher-quality face-edit reprojection.

The anchor-view backends still produce the production UV delta, but this
module keeps a richer decomposition beside it:

* ``base_color_delta`` carries low-frequency makeup paint.
* ``detail_residual`` carries high-frequency accents.
* ``alpha_confidence`` records where the atlas should supervise refinement.
* ``owner_view`` preserves the single-authoritative-owner provenance.

The atlas is intentionally numpy-only so it is cheap to build during every
run and can later become a learnable torch parameter in the refiner.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def _cv2():
    import cv2  # noqa: PLC0415

    return cv2


def _blur_rgb(rgb: np.ndarray, sigma: float) -> np.ndarray:
    try:
        cv2 = _cv2()
        return cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    except Exception:
        return rgb.astype(np.float32)


def build_makeup_atlas(
    *,
    uv_delta_rgb: np.ndarray,
    canonical_target_mask: np.ndarray,
    owner_mask: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Build a decomposed atlas artifact from the production UV delta."""
    face_mask = canonical_target_mask.astype(bool)
    delta = uv_delta_rgb.astype(np.float32)

    low = _blur_rgb(delta, sigma=3.0)
    mag = np.mean(np.abs(delta), axis=-1)
    accent = face_mask & (mag >= 42.0)
    base = low.copy()
    detail = delta - low
    detail[~accent] = 0.0
    base[~face_mask] = 0.0
    alpha = np.zeros(face_mask.shape, dtype=np.float32)
    alpha[face_mask] = np.clip(mag[face_mask] / 32.0, 0.15, 1.0)
    return {
        "base_color_delta": base.astype(np.float32),
        "detail_residual": detail.astype(np.float32),
        "alpha_confidence": alpha.astype(np.float32),
        "owner_view": (
            owner_mask.astype(np.int32)
            if owner_mask is not None
            else np.full(face_mask.shape, -1, dtype=np.int32)
        ),
        "meta": {
            "enabled": True,
            "target_pixels": int(np.count_nonzero(face_mask)),
            "accent_pixels": int(np.count_nonzero(accent)),
        },
    }
