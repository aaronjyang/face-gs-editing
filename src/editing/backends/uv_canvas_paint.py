"""Apply a pre-baked UV canvas to the splat without running any diffusion.

This backend is the "writeback only" entry point. It loads a 2D image
authored in canonical UV space (same FLAME UV layout as the bundle's
``canvas_rgb`` / the pipeline's ``edited_canvas.png``) and treats it as
the edited canvas. The standard pipeline then samples the per-pixel
delta into Gaussians, writes ``features_dc``, and renders anchor views.

Use this when you have a hand-edited or externally-produced UV canvas
(e.g. a face cutout from another identity, a manually painted texture,
or a frozen ``edited_canvas.png`` from a prior run) and want to deposit
it onto the splat without re-running diffusion.

Inputs:
  * ``EditSpec.region_name`` selects the canonical region mask (atomic
    or composite, e.g. ``face_inclusive``).
  * ``FACEGS_UV_CANVAS_PATH`` env var: absolute path to the canvas PNG.
    The image is resized to the canonical canvas size if it does not
    already match.
  * ``FACEGS_UV_CANVAS_LUMA_THRESHOLD`` (optional, default ``8``):
    pixels whose luminance is at or below this threshold are treated as
    "transparent" (no edit) so a black-background cutout is respected.
    Set to ``-1`` to disable the threshold and write everywhere inside
    the region mask.

The backend is intentionally orthogonal to the diffusion stack so it
works in either ``facegs`` or ``facegs-flux`` env without loading any
text-to-image pipeline.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from src.editing.backends.editor_backends import BackendResult, _register
from src.editing.edit_spec import EditSpec
from src.editing.runtime.mask_stack import resolve_canonical_mask


_DEFAULT_LUMA_THRESHOLD: int = 8


def _load_canvas(path: str, *, target_hw: tuple[int, int]) -> np.ndarray:
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"FACEGS_UV_CANVAS_PATH does not point to a file: {path!r}"
        )
    image = Image.open(path).convert("RGB")
    target_size = (int(target_hw[1]), int(target_hw[0]))
    if image.size != target_size:
        image = image.resize(target_size, Image.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return (
        0.299 * rgb[..., 0].astype(np.float32)
        + 0.587 * rgb[..., 1].astype(np.float32)
        + 0.114 * rgb[..., 2].astype(np.float32)
    )


def _resolve_luma_threshold() -> Optional[float]:
    raw = os.environ.get("FACEGS_UV_CANVAS_LUMA_THRESHOLD", "")
    if not raw:
        return float(_DEFAULT_LUMA_THRESHOLD)
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"FACEGS_UV_CANVAS_LUMA_THRESHOLD must be a number, got {raw!r}."
        ) from exc
    if value < 0:
        return None
    return value


def uv_canvas_paint(
    spec: EditSpec,
    canonical: Dict[str, Any],
    pipeline: Any,  # noqa: ARG001 - kept for backend signature parity
) -> BackendResult:
    canvas_path = os.environ.get("FACEGS_UV_CANVAS_PATH", "").strip()
    if not canvas_path:
        raise RuntimeError(
            "uv_canvas_paint backend requires FACEGS_UV_CANVAS_PATH to be set "
            "to a 2D UV-space PNG."
        )

    region = spec.region_name
    canonical_target_mask, mask_diag = resolve_canonical_mask(
        spec=spec,
        canonical=canonical,
        anchor_rgb=None,
        anchor_camera=None,
    )
    canonical_target_mask = canonical_target_mask.astype(bool)
    if not np.any(canonical_target_mask):
        raise RuntimeError(
            f"Region {region!r} resolved to an empty mask; cannot deposit."
        )

    base_canvas_rgba = np.asarray(canonical["canvas_rgb"])
    base_canvas = base_canvas_rgba[..., :3].astype(np.float32)
    height, width = canonical_target_mask.shape

    target_canvas_u8 = _load_canvas(canvas_path, target_hw=(height, width))
    target_canvas = target_canvas_u8.astype(np.float32)

    luma_threshold = _resolve_luma_threshold()
    if luma_threshold is None:
        non_transparent = np.ones_like(canonical_target_mask, dtype=bool)
    else:
        non_transparent = _luminance(target_canvas_u8) > float(luma_threshold)

    deposit_mask = canonical_target_mask & non_transparent
    if not np.any(deposit_mask):
        raise RuntimeError(
            "Canvas has no non-transparent pixels inside the region mask "
            f"(region={region!r}, threshold={luma_threshold!r}). Lower "
            "FACEGS_UV_CANVAS_LUMA_THRESHOLD or check the canvas alignment."
        )

    uv_delta_rgb = np.zeros_like(target_canvas)
    uv_delta_rgb[deposit_mask] = (
        target_canvas[deposit_mask] - base_canvas[deposit_mask]
    )

    owner_mask = np.full(canonical_target_mask.shape, -1, dtype=np.int32)
    owner_mask[deposit_mask] = 0

    diagnostics = {
        "backend": "uv_canvas_paint",
        "canvas_path": canvas_path,
        "canvas_size_loaded": list(target_canvas.shape[:2]),
        "luma_threshold": luma_threshold,
        "mask_stack": mask_diag,
        "region": region,
        "region_pixels": int(canonical_target_mask.sum()),
        "deposit_pixels": int(deposit_mask.sum()),
        "deposit_fraction_of_region": (
            float(deposit_mask.sum()) / float(max(1, canonical_target_mask.sum()))
        ),
        "uv_delta_mean_abs": float(np.mean(np.abs(uv_delta_rgb[deposit_mask])))
        if np.any(deposit_mask)
        else 0.0,
        "uv_delta_p95_abs": float(np.percentile(np.abs(uv_delta_rgb[deposit_mask]), 95))
        if np.any(deposit_mask)
        else 0.0,
    }
    return BackendResult(
        uv_delta_rgb=uv_delta_rgb,
        canonical_target_mask=deposit_mask,
        owner_mask=owner_mask,
        diagnostics=diagnostics,
    )


_register("uv_canvas_paint", uv_canvas_paint)
