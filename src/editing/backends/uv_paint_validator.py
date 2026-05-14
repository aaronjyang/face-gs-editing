"""Phase B-1 validator: paint a known pattern into the canonical UV canvas.

Where :mod:`gaussian_paint_validator` writes per-Gaussian colors directly,
this backend writes a 2D pattern into the canonical UV canvas and lets the
orchestrator's standard sampling path turn that into per-Gaussian colors.

The pattern is a two-tone half-and-half plus a thin orientation stripe:

  * Left half of the region's UV bounding box: red   ``(220, 30, 30)``.
  * Right half:                                green ``(40, 200, 60)``.
  * A 1-pixel wide horizontal stripe at the middle row: cyan
    ``(0, 200, 220)`` so we can see if the texel-to-Gaussian sampling
    swaps U/V or rotates the canvas.

If the rendered avatar shows the same red/green halves with a sliver of
cyan band roughly bisecting them, the canonical-UV -> per-Gaussian
sampling is correct. Most failure modes here are lossy: the pattern
arrives smeared, transposed, or coloured with neutral skin tones - all of
which point at a specific bug (UV flip, channel swap, base-canvas-not-
applied, etc.).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from src.editing.backends.editor_backends import BackendResult, _register
from src.editing.edit_spec import EditSpec
from src.editing.runtime.mask_stack import resolve_canonical_mask


_LEFT_RGB: Tuple[float, float, float] = (220.0, 30.0, 30.0)
_RIGHT_RGB: Tuple[float, float, float] = (40.0, 200.0, 60.0)
_STRIPE_RGB: Tuple[float, float, float] = (0.0, 200.0, 220.0)


def uv_paint_validator(
    spec: EditSpec,
    canonical: Dict[str, Any],
    pipeline: Any,
) -> BackendResult:
    region = spec.region_name
    canonical_target_mask, mask_diag = resolve_canonical_mask(
        spec=spec,
        canonical=canonical,
        anchor_rgb=None,
        anchor_camera=None,
    )
    canonical_target_mask = canonical_target_mask.astype(bool)
    base_canvas = canonical["canvas_rgb"].astype(np.float32)
    height, width = canonical_target_mask.shape

    ys, xs = np.where(canonical_target_mask)
    if xs.size == 0:
        raise RuntimeError(
            f"Region {region!r} has an empty hard editability mask; cannot run validator."
        )
    x_split = float(np.median(xs))
    y_stripe = int(round(np.median(ys)))

    target_canvas = np.zeros((height, width, 3), dtype=np.float32)
    left_pixels = canonical_target_mask & (np.arange(width)[None, :] < x_split)
    right_pixels = canonical_target_mask & ~left_pixels
    target_canvas[left_pixels] = np.asarray(_LEFT_RGB, dtype=np.float32)
    target_canvas[right_pixels] = np.asarray(_RIGHT_RGB, dtype=np.float32)

    if 0 <= y_stripe < height:
        stripe_row = np.zeros((width,), dtype=bool)
        stripe_row[:] = canonical_target_mask[y_stripe]
        target_canvas[y_stripe, stripe_row] = np.asarray(_STRIPE_RGB, dtype=np.float32)

    uv_delta_rgb = np.zeros_like(target_canvas)
    uv_delta_rgb[canonical_target_mask] = (
        target_canvas[canonical_target_mask] - base_canvas[canonical_target_mask]
    )

    diagnostics = {
        "backend": "uv_paint_validator",
        "mask_stack": mask_diag,
        "region": region,
        "x_split_pixel": x_split,
        "y_stripe_pixel": y_stripe,
        "left_rgb": list(_LEFT_RGB),
        "right_rgb": list(_RIGHT_RGB),
        "stripe_rgb": list(_STRIPE_RGB),
        "target_pixels": int(canonical_target_mask.sum()),
    }
    return BackendResult(
        uv_delta_rgb=uv_delta_rgb,
        canonical_target_mask=canonical_target_mask,
        owner_mask=None,
        diagnostics=diagnostics,
    )


_register("uv_paint_validator", uv_paint_validator)
