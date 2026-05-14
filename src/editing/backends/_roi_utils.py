"""Shared ROI-cropping helpers for the anchor-view editor backends.

Every backend that runs a 2D diffusion model on a rendered face must:

  1. Project the canonical region mask into view space.
  2. Compute a tight bounding box around the projected mask.
  3. Pad the bbox so the diffusion model sees a bit of skin context around
     the edited region, then crop both the rendered RGB and the mask.
  4. Resize the crop to whatever native resolution the diffusion model
     wants (512 for SD1.5 / IP2P, 1024 for SDXL).
  5. Run the model.
  6. Resize the edited crop back, paste it into a copy of the rendered
     full frame, and compute ``view_delta = edited_full - rendered``.

These functions live here so all backends share one definition. The deep
research report mandates this crop-and-uncrop pattern explicitly
(Section 6: "crop with padding, record crop coords, run, then un-crop").
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image


def bbox_of_mask(mask: np.ndarray, padding: int, image_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Return ``(x0, y0, x1, y1)`` for a mask, padded and clamped.

    Args:
        mask: 2D mask, treated as boolean via ``mask > 0.5``.
        padding: pixels added on each side. Clamped to image bounds.
        image_shape: ``(height, width)`` of the source image.

    Raises:
        RuntimeError: if the mask has zero positive pixels (caller should
            handle "region not visible" themselves).
    """
    ys, xs = np.where(mask > 0.5)
    if xs.size == 0:
        raise RuntimeError("View mask is empty; cannot compute ROI bbox.")
    h, w = image_shape
    x0 = max(0, int(xs.min()) - int(padding))
    y0 = max(0, int(ys.min()) - int(padding))
    x1 = min(w, int(xs.max()) + 1 + int(padding))
    y1 = min(h, int(ys.max()) + 1 + int(padding))
    return x0, y0, x1, y1


def resize_uint8(image: np.ndarray, size: Tuple[int, int], mode: str = "lanczos") -> np.ndarray:
    """Resize a uint8 image (HxW or HxWxC) to ``(width, height) = size``.

    ``mode`` is ``"lanczos"`` for RGB images and ``"nearest"`` for masks
    or any binary control input where resampling must not introduce new
    intermediate values.
    """
    if mode == "lanczos":
        resample = Image.LANCZOS
    elif mode == "nearest":
        resample = Image.NEAREST
    elif mode == "bilinear":
        resample = Image.BILINEAR
    else:
        raise ValueError(f"unknown resize mode {mode!r}.")
    pil = Image.fromarray(image)
    out = pil.resize(size, resample)
    return np.asarray(out)


def resize_mask01(mask01: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize a float mask in ``[0, 1]`` to ``(width, height) = size`` using nearest-neighbor."""
    mask_u8 = (np.clip(mask01, 0.0, 1.0) * 255.0).astype(np.uint8)
    out_u8 = resize_uint8(mask_u8, size, mode="nearest")
    return (out_u8.astype(np.float32) / 255.0).clip(0.0, 1.0)
