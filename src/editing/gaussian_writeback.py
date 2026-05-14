"""Sample a canonical-UV RGB delta onto Gaussian records.

The new pipeline produces a ``uv_delta_rgb`` ``[Hu, Wu, 3]`` float canvas
(in [-255, 255]) and a ``canonical_target_mask`` ``[Hu, Wu]`` bool. This
module reads each Gaussian's ``canonical_uv`` location, bilinearly
samples the original canvas + delta there to compute the new RGB, and
returns ``(edited_ids, edited_rgb)`` ready for
:func:`src.ns.appearance_edit.apply_appearance_edits`.

There are no appearance gates here. The runtime filters are:

1. The Gaussian's UV must land inside ``canonical_target_mask``.
2. The Gaussian's region membership for the spec's region must exceed
   ``region_membership_floor`` (default 0.05). This is structural - it
   protects against the case where two FLAME regions share a UV island
   and a Gaussian "lives" entirely in the wrong one. Per Phase E we
   keep this floor low and only raise it if a specific failure mode
   shows up. Full-face composite edits are the exception: their target
   mask is already the semantic union, so the membership floor is relaxed
   to avoid dropping sparse nose/lip Gaussians.

Compare to the old codepath: there are no edit-strength profiles, no
preserve-mass calculation, no core/ring feathering, no support-confidence
gates, no membership_gamma, no delta-scale knob. The plan is "the diffusion
model wrote what it wrote; we deposit that into the right Gaussians and
we are done".
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.face.canonical_canvas import bilinear_sample_rgb
from src.face.types import CanonicalGaussianRecord


_FULL_FACE_WRITEBACK_REGIONS = (
    "face",
    "skin",
    "nose",
    "lips",
    "upper_lip",
    "lower_lip",
    "mouth_outer",
    "cheeks",
    "left_cheek",
    "right_cheek",
    "forehead",
    "central_forehead",
    "chin",
    "brows",
    "left_brow",
    "right_brow",
    "under_eye",
    "left_under_eye",
    "right_under_eye",
)

_FULL_FACE_COMPOSITE_REGIONS = {"face", "full_face", "skin", "face_inclusive"}


def _membership_names_for_region(region_name: str) -> Tuple[str, ...]:
    """Return structural membership keys accepted for a writeback region.

    Full-face edits are intentionally a semantic union: a Gaussian can live
    in a more specific VHAP/FLAME part such as ``lips`` or ``nose`` without
    carrying enough broad ``face`` membership. Requiring only ``face`` was
    dropping lip Gaussians even when the UV edit clearly covered them.
    """

    region = str(region_name).lower()
    if region in _FULL_FACE_COMPOSITE_REGIONS:
        return _FULL_FACE_WRITEBACK_REGIONS
    return (region_name,)


def _effective_membership_floor(region_name: str, requested_floor: float) -> float:
    """Return the structural floor used during Gaussian writeback.

    For full-face cosmetic edits, the canonical target mask is already a
    resolved union of face, lips, nose, and brows. Keeping the old soft
    membership floor on top of that removed most nose-tip Gaussians because
    the nose raster is sparse/high-curvature in the canonical bundle. The
    mask is the authoritative write gate for these composite edits.
    """

    region = str(region_name).strip().lower()
    if region in _FULL_FACE_COMPOSITE_REGIONS:
        return 0.0
    return float(requested_floor)


def _record_membership(record: CanonicalGaussianRecord, names: Sequence[str]) -> float:
    memberships = record.region_membership or {}
    return max((float(memberships.get(name, 0.0)) for name in names), default=0.0)


def sample_uv_delta_into_records(
    *,
    records: Sequence[CanonicalGaussianRecord],
    base_canvas: np.ndarray,
    uv_delta_rgb: np.ndarray,
    canonical_target_mask: np.ndarray,
    uv_target_rgb: Optional[np.ndarray] = None,
    region_name: str,
    region_membership_floor: float = 0.05,
    min_delta_abs: float = 1.0,
) -> Tuple[List[int], List[List[float]], Dict[str, Any]]:
    """Look up per-Gaussian RGB by sampling ``base_canvas + uv_delta`` at
    each Gaussian's canonical UV.

    Args:
        records: per-Gaussian canonical mapping records (already loaded
            from ``canonical["records"]``).
        base_canvas: ``[Hu, Wu, 3]`` uint8 - the original FLAME atlas
            canvas. The UV delta is applied additively to it.
        uv_delta_rgb: ``[Hu, Wu, 3]`` float32 - the backend's per-texel
            delta in [-255, 255].
        canonical_target_mask: ``[Hu, Wu]`` bool - the hard region mask.
        region_name: which entry in ``record.region_membership`` to look up.
        region_membership_floor: structural gate; see module docstring.
        min_delta_abs: skip Gaussians whose bilinearly sampled UV delta has
            no meaningful channel change. This prevents broad semantic masks
            from flattening SH on texels the editor did not actually touch.

    Returns:
        Tuple of ``(edited_ids, edited_rgb, stats)``. ``edited_rgb`` is
        in [0, 255] uint-friendly floats, matching the convention of
        :func:`apply_appearance_edits`.
    """
    if base_canvas.dtype != np.uint8:
        raise ValueError(f"base_canvas must be uint8; got {base_canvas.dtype}.")
    if base_canvas.shape != uv_delta_rgb.shape:
        raise ValueError(
            f"base_canvas {base_canvas.shape} and uv_delta_rgb "
            f"{uv_delta_rgb.shape} must match."
        )
    if canonical_target_mask.shape != base_canvas.shape[:2]:
        raise ValueError(
            f"canonical_target_mask {canonical_target_mask.shape} does not "
            f"match canvas {base_canvas.shape[:2]}."
        )

    edited_canvas = compose_edited_canvas(
        base_canvas=base_canvas,
        uv_delta_rgb=uv_delta_rgb,
        canonical_target_mask=canonical_target_mask,
        uv_target_rgb=uv_target_rgb,
    )

    target_bool = canonical_target_mask > 0
    height, width = canonical_target_mask.shape

    edited_ids: List[int] = []
    edited_rgb: List[List[float]] = []
    skipped_membership = 0
    skipped_outside_mask = 0
    skipped_no_uv = 0
    skipped_delta_below_floor = 0
    membership_names = _membership_names_for_region(region_name)
    effective_membership_floor = _effective_membership_floor(
        region_name, float(region_membership_floor)
    )

    for record in records:
        if record.canonical_uv is None or not record.canonical_visible:
            skipped_no_uv += 1
            continue
        u = float(record.canonical_uv[0])
        v = float(record.canonical_uv[1])
        if u < 0.0 or v < 0.0 or u >= width or v >= height:
            skipped_outside_mask += 1
            continue
        u_int = int(round(u))
        v_int = int(round(v))
        u_int = max(0, min(width - 1, u_int))
        v_int = max(0, min(height - 1, v_int))
        if not target_bool[v_int, u_int]:
            skipped_outside_mask += 1
            continue
        membership = _record_membership(record, membership_names)
        if membership < effective_membership_floor:
            skipped_membership += 1
            continue
        delta_rgb = bilinear_sample_rgb(uv_delta_rgb.astype(np.float32), u, v)
        if float(np.max(np.abs(delta_rgb))) < float(min_delta_abs):
            skipped_delta_below_floor += 1
            continue
        rgb = bilinear_sample_rgb(edited_canvas, u, v)
        edited_ids.append(int(record.gaussian_id))
        edited_rgb.append([float(rgb[0]), float(rgb[1]), float(rgb[2])])

    stats: Dict[str, Any] = {
        "num_records": int(len(records)),
        "num_edited": int(len(edited_ids)),
        "skipped_no_uv": int(skipped_no_uv),
        "skipped_outside_mask": int(skipped_outside_mask),
        "skipped_membership_below_floor": int(skipped_membership),
        "skipped_delta_below_floor": int(skipped_delta_below_floor),
        "region_membership_floor": float(region_membership_floor),
        "effective_region_membership_floor": float(effective_membership_floor),
        "region_membership_names": list(membership_names),
        "min_delta_abs": float(min_delta_abs),
        "region_name": region_name,
    }
    return edited_ids, edited_rgb, stats


def apply_uv_delta_to_canvas(base_canvas: np.ndarray, uv_delta_rgb: np.ndarray) -> np.ndarray:
    """Convenience: ``clip(base + delta, 0, 255).astype(uint8)``."""
    return np.clip(
        base_canvas.astype(np.float32) + uv_delta_rgb.astype(np.float32),
        0.0,
        255.0,
    ).astype(np.uint8)


def compose_edited_canvas(
    *,
    base_canvas: np.ndarray,
    uv_delta_rgb: np.ndarray,
    canonical_target_mask: np.ndarray,
    uv_target_rgb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compose the diagnostic/writeback UV canvas.

    Default behavior is historical ``base + delta``. When ``uv_target_rgb`` is
    present, covered texels use that absolute target color directly so the
    model's projected edit is not re-mixed with the original canonical atlas.
    """
    edited = apply_uv_delta_to_canvas(base_canvas, uv_delta_rgb)
    if uv_target_rgb is None:
        return edited
    if uv_target_rgb.shape != base_canvas.shape:
        raise ValueError(
            f"uv_target_rgb {uv_target_rgb.shape} must match base_canvas {base_canvas.shape}."
        )
    keep = np.asarray(canonical_target_mask) > 0
    target = np.clip(np.asarray(uv_target_rgb, dtype=np.float32), 0.0, 255.0).astype(np.uint8)
    edited = edited.copy()
    edited[keep] = target[keep]
    return edited
