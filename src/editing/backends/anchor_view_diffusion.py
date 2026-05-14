"""Phase D production editor: anchor-view SDXL inpaint with ROI cropping
and single-owner sequential UV deposition.

For each anchor view (default n=1, escape-hatch up to whatever the spec
asks for):

  1. Render the avatar through that camera at native resolution.
  2. Forward-project the canonical region mask onto the view via
     barycentric splatting (``project_canonical_mask_to_view``).
  3. Compute a tight bbox around the projected mask, expand it by
     ``ROI_PADDING_PIXELS``, and crop the view to that bbox.
  4. Resize the crop to 1024x1024 (SDXL native).
  5. Run :func:`run_sdxl_inpaint` with IP-Adapter explicitly disabled and
     the project's hardcoded negative prompt.
  6. Resize the inpaint result back to the crop's native size and paste
     it into a full-resolution edited frame.
  7. Compute the view delta = edited - rendered, mask it by the
     projected region mask.
  8. Back-project the view delta into the canonical UV via
     ``project_view_delta_to_uv``.
  9. Sequential single-owner deposition: for the second and subsequent
     anchors, only write into texels the running ``owner_mask`` says
     are still unowned.

After all anchors run, the only post-backend gate is the
``canonical_target_mask`` AND with the union of per-anchor coverage.
This is the "Phase E" gate from the plan and is the only one in the
pipeline.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.editing.backends._roi_utils import (
    bbox_of_mask as _bbox_of_mask,
    resize_mask01 as _resize_mask01,
    resize_uint8 as _resize_uint8,
)
from src.editing.backends.editor_backends import BackendResult, _register
from src.editing.backends.sdxl_inpaint import (
    default_sdxl_inpaint_dir,
    run_sdxl_inpaint,
)
from src.editing.edit_spec import EditSpec
from src.editing.runtime.anchor_view_selector import select_anchor_views
from src.editing.runtime.mask_stack import resolve_canonical_mask
from src.editing.runtime.view_to_uv import (
    project_canonical_mask_to_view,
    project_view_delta_to_uv,
)
from src.face.edit_runner_utils import render_rgb_uint8
from src.ns.camera_utils import get_dataset_cameras


ROI_PADDING_PIXELS = 64


def _process_anchor(
    *,
    pipeline: Any,
    camera: Any,
    proxy: Any,
    canonical_target_mask: np.ndarray,
    spec: EditSpec,
    sdxl_dir: str,
    device: str,
    dtype: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    rendered = render_rgb_uint8(pipeline, camera)
    view_h, view_w = rendered.shape[:2]

    view_target_mask = project_canonical_mask_to_view(
        camera=camera,
        proxy=proxy,
        canonical_mask=canonical_target_mask.astype(np.float32),
        view_shape=(view_h, view_w),
    )
    visible = view_target_mask > 0.5
    if not np.any(visible):
        return (
            np.zeros((canonical_target_mask.shape[0], canonical_target_mask.shape[1], 3), dtype=np.float32),
            np.zeros(canonical_target_mask.shape, dtype=bool),
            {"skipped": "region not visible from this anchor"},
        )

    x0, y0, x1, y1 = _bbox_of_mask(view_target_mask, ROI_PADDING_PIXELS, (view_h, view_w))
    crop_view = rendered[y0:y1, x0:x1]
    crop_mask = view_target_mask[y0:y1, x0:x1]

    crop_view_1024 = _resize_uint8(crop_view, (1024, 1024), mode="lanczos")
    crop_mask_1024 = _resize_mask01(crop_mask, (1024, 1024))

    edited_1024, sdxl_mode = run_sdxl_inpaint(
        image_rgb=crop_view_1024,
        mask01=crop_mask_1024,
        prompt=spec.prompt,
        model_dir=sdxl_dir,
        device=device,
        dtype=dtype,
        seed=spec.seed,
        disable_ip_adapter=True,
    )

    crop_h = y1 - y0
    crop_w = x1 - x0
    edited_crop = _resize_uint8(edited_1024, (crop_w, crop_h), mode="lanczos")

    edited_full = rendered.copy()
    edited_full[y0:y1, x0:x1] = edited_crop

    view_delta = edited_full.astype(np.float32) - rendered.astype(np.float32)
    view_delta[~visible] = 0.0

    uv_height, uv_width = canonical_target_mask.shape
    uv_delta, uv_coverage = project_view_delta_to_uv(
        camera=camera,
        proxy=proxy,
        view_delta_rgb=view_delta,
        view_mask=visible.astype(np.float32),
        uv_size=(uv_height, uv_width),
    )

    diag = {
        "sdxl_mode": sdxl_mode,
        "view_shape": [int(view_h), int(view_w)],
        "view_visible_pixels": int(visible.sum()),
        "roi_xyxy": [int(x0), int(y0), int(x1), int(y1)],
        "view_delta_max_abs": float(np.max(np.abs(view_delta))),
        "uv_coverage_pixels": int(uv_coverage.sum()),
    }
    return uv_delta, uv_coverage, diag


def anchor_view_diffusion(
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
    proxy = canonical["surface_proxy"]
    if proxy is None:
        raise RuntimeError("anchor_view_diffusion requires canonical['surface_proxy'].")

    camera_entries = get_dataset_cameras(pipeline)
    anchors = select_anchor_views(
        canonical=canonical,
        camera_entries=camera_entries,
        n_anchors=int(spec.n_anchors),
    )

    sdxl_dir = default_sdxl_inpaint_dir()
    if sdxl_dir is None:
        raise FileNotFoundError(
            "SDXL inpaint model dir not found. Set FACEGS_SDXL_INPAINT_LOCAL_DIR."
        )
    device = os.environ.get("FACEGS_DEVICE", "cuda")
    dtype = os.environ.get("FACEGS_DTYPE", "float16")

    uv_height, uv_width = canonical_target_mask.shape
    accumulated_delta = np.zeros((uv_height, uv_width, 3), dtype=np.float32)
    owner_mask = np.full((uv_height, uv_width), -1, dtype=np.int32)
    per_anchor_diag: List[Dict[str, Any]] = []

    for anchor_idx, anchor in enumerate(anchors):
        uv_delta, uv_coverage, diag = _process_anchor(
            pipeline=pipeline,
            camera=anchor.camera,
            proxy=proxy,
            canonical_target_mask=canonical_target_mask,
            spec=spec,
            sdxl_dir=sdxl_dir,
            device=device,
            dtype=dtype,
        )
        unowned = owner_mask < 0
        deposit = uv_coverage & unowned
        if np.any(deposit):
            accumulated_delta[deposit] = uv_delta[deposit]
            owner_mask[deposit] = anchor_idx
        diag["image_idx"] = int(anchor.image_idx)
        diag["anchor_priority"] = int(anchor_idx)
        diag["angular_offset_deg"] = float(anchor.angular_offset_deg)
        diag["uv_pixels_deposited"] = int(np.count_nonzero(deposit))
        per_anchor_diag.append(diag)

    keep = canonical_target_mask & (owner_mask >= 0)
    gated_uv_delta = np.zeros_like(accumulated_delta)
    gated_uv_delta[keep] = accumulated_delta[keep]

    diagnostics = {
        "backend": "anchor_view_diffusion",
        "mask_stack": mask_diag,
        "region": region,
        "n_anchors": int(spec.n_anchors),
        "per_anchor": per_anchor_diag,
        "uv_kept_pixels": int(keep.sum()),
        "uv_target_pixels": int(canonical_target_mask.sum()),
        "uv_kept_fraction": (
            float(keep.sum()) / max(1.0, float(canonical_target_mask.sum()))
        ),
    }
    return BackendResult(
        uv_delta_rgb=gated_uv_delta,
        canonical_target_mask=canonical_target_mask,
        owner_mask=owner_mask,
        diagnostics=diagnostics,
    )


_register("anchor_view_diffusion", anchor_view_diffusion)
