"""Anchor-view editor: SDXL Img2Img (no ControlNet).

Counterpart to :mod:`anchor_view_diffusion` (which is SDXL Inpaint).
The mask is **not** consumed by diffusion here; it acts as the UV
write-gate only. Combined with ``render_only_target=True`` (default),
this produces the boldest color/texture changes of any backend.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from src.editing.backends._anchor_view_runner import (
    EDITOR_MODE_IMG2IMG,
    run_anchor_view_pipeline,
)
from src.editing.backends._prompt_templates import amplify
from src.editing.backends.editor_backends import _register
from src.editing.backends.sdxl_img2img import (
    SDXL_NATIVE_RES,
    default_sdxl_base_dir,
    run_sdxl_img2img,
)
from src.editing.edit_spec import EditSpec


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
    sdxl_dir = default_sdxl_base_dir()
    if sdxl_dir is None:
        raise FileNotFoundError(
            "SDXL base/inpaint dir not found. Set FACEGS_SDXL_BASE_LOCAL_DIR "
            "or FACEGS_SDXL_INPAINT_LOCAL_DIR."
        )
    pos, neg = amplify(prompt, region=region, mode=EDITOR_MODE_IMG2IMG, enable=prompt_amplify)
    arr, mode = run_sdxl_img2img(
        image_rgb=image_rgb,
        prompt=pos,
        model_dir=sdxl_dir,
        device=device,
        dtype=dtype,
        seed=int(seed),
        negative_prompt=neg,
    )
    return arr, mode


def anchor_view_img2img(
    spec: EditSpec,
    canonical: Dict[str, Any],
    pipeline: Any,
):
    return run_anchor_view_pipeline(
        spec=spec,
        canonical=canonical,
        pipeline=pipeline,
        editor_fn=_editor_fn,
        control_provider=None,
        native_res=SDXL_NATIVE_RES,
        backend_name="anchor_view_img2img",
        editor_mode_label="sdxl_img2img",
        editor_extra={
            "region": spec.region_name,
            "prompt_amplify": bool(spec.prompt_amplify),
        },
    )


_register("anchor_view_img2img", anchor_view_img2img)
