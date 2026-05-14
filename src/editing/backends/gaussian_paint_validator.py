"""Phase B-0 validator: paint region Gaussians directly with two flat colors.

This backend bypasses the diffusion path entirely. For every Gaussian that
sits inside the spec region (per ``record.region_membership[region_name]``),
we assign:

  * red  ``(220, 30, 30)``  to those whose canonical UV ``u`` is on the
    LEFT half of the region UV bounding box,
  * dark brown  ``(60, 35, 25)`` to those on the right half.

The split is purely diagnostic: if the rendered avatar shows two cleanly
divided color halves, then ``apply_appearance_edits`` and the renderer
agree on what "edit Gaussian k to color C" means. If the colors come
out muddy or in the wrong place, the bug is in the Gaussian writeback,
not in the diffusion stack - and chasing it before any diffusion runs
is much cheaper.

Returned ``BackendResult`` has:

  * ``uv_delta_rgb`` carrying the same paint values rasterised into the
    canonical UV at each touched Gaussian's UV (so the UV-delta image
    artifact also visually shows the split). Texels untouched by any
    region Gaussian remain zero.
  * ``canonical_target_mask`` = the hard binary region mask.
  * ``owner_mask`` left None.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from src.editing.backends.editor_backends import BackendResult, _register
from src.editing.edit_spec import EditSpec
from src.editing.runtime.mask_stack import resolve_canonical_mask


_LEFT_RGB: Tuple[float, float, float] = (220.0, 30.0, 30.0)
_RIGHT_RGB: Tuple[float, float, float] = (60.0, 35.0, 25.0)


def gaussian_paint_validator(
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

    base_canvas = canonical["canvas_rgb"]
    height, width = canonical_target_mask.shape

    records = canonical.get("records") or []
    if not records:
        raise RuntimeError("Canonical bundle has no per-Gaussian records.")

    target_us: List[float] = []
    target_vs: List[float] = []
    target_idx: List[int] = []
    for ridx, record in enumerate(records):
        if record.canonical_uv is None or not record.canonical_visible:
            continue
        u = float(record.canonical_uv[0])
        v = float(record.canonical_uv[1])
        if not (0.0 <= u < width and 0.0 <= v < height):
            continue
        u_int = int(round(u))
        v_int = int(round(v))
        u_int = max(0, min(width - 1, u_int))
        v_int = max(0, min(height - 1, v_int))
        if not canonical_target_mask[v_int, u_int]:
            continue
        if float(record.region_membership.get(region, 0.0)) < 0.05:
            continue
        target_us.append(u)
        target_vs.append(v)
        target_idx.append(ridx)

    if not target_idx:
        raise RuntimeError(
            f"Region {region!r} has no Gaussians passing the structural floor."
        )

    u_arr = np.asarray(target_us, dtype=np.float64)
    u_split = float(np.median(u_arr))
    is_left = u_arr < u_split

    uv_delta_rgb = np.zeros((height, width, 3), dtype=np.float32)
    base_f = base_canvas.astype(np.float32)
    for k, ridx in enumerate(target_idx):
        u_int = max(0, min(width - 1, int(round(target_us[k]))))
        v_int = max(0, min(height - 1, int(round(target_vs[k]))))
        target_color = np.asarray(_LEFT_RGB if is_left[k] else _RIGHT_RGB, dtype=np.float32)
        uv_delta_rgb[v_int, u_int] = target_color - base_f[v_int, u_int]

    diagnostics = {
        "backend": "gaussian_paint_validator",
        "mask_stack": mask_diag,
        "region": region,
        "num_target_gaussians": int(len(target_idx)),
        "u_split_pixel": u_split,
        "left_rgb": list(_LEFT_RGB),
        "right_rgb": list(_RIGHT_RGB),
    }
    return BackendResult(
        uv_delta_rgb=uv_delta_rgb,
        canonical_target_mask=canonical_target_mask,
        owner_mask=None,
        diagnostics=diagnostics,
    )


_register("gaussian_paint_validator", gaussian_paint_validator)
