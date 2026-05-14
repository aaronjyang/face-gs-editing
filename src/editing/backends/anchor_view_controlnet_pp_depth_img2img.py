"""Anchor-view editor: SD1.5 + ControlNet++ Depth (liming-ai) Img2Img."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from src.editing.backends._anchor_view_runner import (
    EDITOR_MODE_IMG2IMG,
    run_anchor_view_pipeline,
)
from src.editing.backends._geometry_conditioning import depth_to_uint8
from src.editing.backends._prompt_templates import amplify
from src.editing.backends.anchor_view_controlnet_pp_depth import (
    PP_DEPTH_RELPATH,
    _default_pp_depth_dir,
)
from src.editing.backends.editor_backends import _register
from src.editing.backends.sd15_controlnet_img2img import (
    SD15_NATIVE_RES,
    default_sd15_base_dir,
    run_sd15_controlnet_img2img,
)
from src.editing.edit_spec import EditSpec


def _control_provider(rendered_full, depth_2d, alpha_2d, K, view_target_mask):
    return depth_to_uint8(depth_2d, alpha_2d)


def _editor_fn(
    *,
    image_rgb,
    control_rgb,
    mask01,
    prompt,
    seed,
    device,
    dtype,
    region: str,
    prompt_amplify: bool,
    **kwargs,
):
    if control_rgb is None:
        raise RuntimeError(
            "anchor_view_controlnet_pp_depth_img2img requires a control image."
        )
    sd15_dir = default_sd15_base_dir()
    if sd15_dir is None:
        raise FileNotFoundError(
            "SD1.5 base dir not found. Set FACEGS_SD15_BASE_LOCAL_DIR."
        )
    cn_dir = _default_pp_depth_dir()
    if cn_dir is None:
        raise FileNotFoundError(
            "ControlNet++ depth weights not found. Set "
            "FACEGS_CONTROLNET_PP_DEPTH_LOCAL_DIR."
        )
    pos, neg = amplify(prompt, region=region, mode=EDITOR_MODE_IMG2IMG, enable=prompt_amplify)
    arr, mode = run_sd15_controlnet_img2img(
        image_rgb=image_rgb,
        control_image_rgb=control_rgb,
        prompt=pos,
        sd15_base_dir=sd15_dir,
        controlnet_dir=cn_dir,
        device=device,
        dtype=dtype,
        seed=int(seed),
        negative_prompt=neg,
    )
    return arr, mode


def anchor_view_controlnet_pp_depth_img2img(
    spec: EditSpec,
    canonical: Dict[str, Any],
    pipeline: Any,
):
    return run_anchor_view_pipeline(
        spec=spec,
        canonical=canonical,
        pipeline=pipeline,
        editor_fn=_editor_fn,
        control_provider=_control_provider,
        native_res=SD15_NATIVE_RES,
        backend_name="anchor_view_controlnet_pp_depth_img2img",
        editor_mode_label="sd15_controlnet_pp_depth_img2img",
        editor_extra={
            "region": spec.region_name,
            "prompt_amplify": bool(spec.prompt_amplify),
        },
    )


_register(
    "anchor_view_controlnet_pp_depth_img2img",
    anchor_view_controlnet_pp_depth_img2img,
)
