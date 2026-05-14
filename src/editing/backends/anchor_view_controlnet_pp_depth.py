"""Anchor-view editor with SD1.5 + ControlNet++ Depth (liming-ai).

Identical conditioning + hyperparameters to the SD1.5 Depth backend, but
loads the ControlNet++ depth checkpoint shipped on the
``limingcv/ControlNet-Plus-Plus`` HF Space at
``checkpoints/depth/controlnet/`` (both ``config.json`` and
``diffusion_pytorch_model.safetensors`` live there, so we can load via
``ControlNetModel.from_pretrained`` like a normal diffusers ControlNet
repo).

Settings: SD1.5 inpaint backbone at 512x512, UniPC scheduler, 20
inference steps, CFG 9.0, conditioning_scale 1.0.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.editing.backends._geometry_conditioning import (
    depth_to_uint8,
    render_rgb_depth_alpha,
)
from src.editing.backends._roi_utils import (
    bbox_of_mask,
    resize_mask01,
    resize_uint8,
)
from src.editing.backends.editor_backends import BackendResult, _register
from src.editing.backends.model_paths import existing_model_dir
from src.editing.backends.sd15_controlnet_inpaint import (
    SD15_NATIVE_RES,
    default_sd15_inpaint_dir,
    run_sd15_controlnet_inpaint,
)
from src.editing.edit_spec import EditSpec
from src.editing.runtime.anchor_view_selector import select_anchor_views
from src.editing.runtime.mask_stack import resolve_canonical_mask
from src.editing.runtime.view_to_uv import (
    project_canonical_mask_to_view,
    project_view_delta_to_uv,
)
from src.ns.camera_utils import get_dataset_cameras


ROI_PADDING_PIXELS = 64
PP_DEPTH_RELPATH = "ControlNet-Plus-Plus/checkpoints/depth/controlnet"


def _default_pp_depth_dir() -> Optional[str]:
    """Return the ControlNet++ depth controlnet directory."""
    return existing_model_dir(
        PP_DEPTH_RELPATH,
        env_var="FACEGS_CONTROLNET_PP_DEPTH_LOCAL_DIR",
    )


def _process_anchor(
    *,
    pipeline: Any,
    camera: Any,
    proxy: Any,
    canonical_target_mask: np.ndarray,
    spec: EditSpec,
    sd15_inpaint_dir: str,
    controlnet_dir: str,
    device: str,
    dtype: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    rendered, depth_2d, alpha_2d = render_rgb_depth_alpha(pipeline, camera)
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
            np.zeros(
                (canonical_target_mask.shape[0], canonical_target_mask.shape[1], 3),
                dtype=np.float32,
            ),
            np.zeros(canonical_target_mask.shape, dtype=bool),
            {"skipped": "region not visible from this anchor"},
        )

    x0, y0, x1, y1 = bbox_of_mask(view_target_mask, ROI_PADDING_PIXELS, (view_h, view_w))
    crop_view = rendered[y0:y1, x0:x1]
    crop_mask = view_target_mask[y0:y1, x0:x1]
    crop_depth = depth_2d[y0:y1, x0:x1]
    crop_alpha = alpha_2d[y0:y1, x0:x1]
    crop_depth_rgb = depth_to_uint8(crop_depth, crop_alpha)

    crop_view_n = resize_uint8(
        crop_view, (SD15_NATIVE_RES, SD15_NATIVE_RES), mode="lanczos"
    )
    crop_mask_n = resize_mask01(crop_mask, (SD15_NATIVE_RES, SD15_NATIVE_RES))
    crop_depth_n = resize_uint8(
        crop_depth_rgb, (SD15_NATIVE_RES, SD15_NATIVE_RES), mode="bilinear"
    )

    edited_n, mode = run_sd15_controlnet_inpaint(
        image_rgb=crop_view_n,
        mask01=crop_mask_n,
        control_image_rgb=crop_depth_n,
        prompt=spec.prompt,
        sd15_inpaint_dir=sd15_inpaint_dir,
        controlnet_dir=controlnet_dir,
        device=device,
        dtype=dtype,
        seed=spec.seed,
    )

    crop_h = y1 - y0
    crop_w = x1 - x0
    edited_crop = resize_uint8(edited_n, (crop_w, crop_h), mode="lanczos")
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
        "controlnet_mode": mode,
        "controlnet_variant": "controlnet_plus_plus_depth_sd15",
        "view_shape": [int(view_h), int(view_w)],
        "view_visible_pixels": int(visible.sum()),
        "roi_xyxy": [int(x0), int(y0), int(x1), int(y1)],
        "view_delta_max_abs": float(np.max(np.abs(view_delta))),
        "uv_coverage_pixels": int(uv_coverage.sum()),
    }
    return uv_delta, uv_coverage, diag


def anchor_view_controlnet_pp_depth(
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
        raise RuntimeError(
            "anchor_view_controlnet_pp_depth requires canonical['surface_proxy']."
        )

    camera_entries = get_dataset_cameras(pipeline)
    anchors = select_anchor_views(
        canonical=canonical,
        camera_entries=camera_entries,
        n_anchors=int(spec.n_anchors),
    )

    sd15_dir = default_sd15_inpaint_dir()
    if sd15_dir is None:
        raise FileNotFoundError(
            "SD1.5 inpaint backbone not found. Set FACEGS_SD15_INPAINT_LOCAL_DIR."
        )
    controlnet_dir = _default_pp_depth_dir()
    if controlnet_dir is None:
        raise FileNotFoundError(
            "ControlNet++ depth weights not found. Set "
            "FACEGS_CONTROLNET_PP_DEPTH_LOCAL_DIR or install the "
            "limingcv/ControlNet-Plus-Plus checkpoints/depth/controlnet "
            "directory at the canonical path."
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
            sd15_inpaint_dir=sd15_dir,
            controlnet_dir=controlnet_dir,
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
        "backend": "anchor_view_controlnet_pp_depth",
        "mask_stack": mask_diag,
        "controlnet_id": "limingcv/ControlNet-Plus-Plus@checkpoints/depth/controlnet",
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


_register("anchor_view_controlnet_pp_depth", anchor_view_controlnet_pp_depth)
