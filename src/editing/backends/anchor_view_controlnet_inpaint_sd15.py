"""Anchor-view editor: SD1.5 base + ControlNet-Inpaint (GE "Delete" path).

Uses :func:`run_sd15_controlnet_classic_inpaint` -- the canonical
GaussianEditor combination of the *base* SD1.5 (4-channel UNet) plus
``control_v11p_sd15_inpaint``. The inpaint signal arrives via the
ControlNet head, not via a 9-channel inpaint UNet.

This backend runs through the shared anchor-view runner like the
img2img variants, but the editor function consumes the projected
canonical mask (``mask01``) instead of dropping it.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from src.editing.backends._anchor_view_runner import (
    EDITOR_MODE_INPAINT,
    run_anchor_view_pipeline,
)
from src.editing.backends._prompt_templates import amplify
from src.editing.backends.editor_backends import _register
from src.editing.backends.sd15_controlnet_classic_inpaint import (
    SD15_NATIVE_RES,
    default_inpaint_controlnet_dir,
    run_sd15_controlnet_classic_inpaint,
)
from src.editing.backends.sd15_controlnet_img2img import default_sd15_base_dir
from src.editing.edit_spec import EditSpec


def _editor_fn(
    *,
    image_rgb,
    control_rgb,  # unused: classic inpaint synthesises its own control
    mask01,
    prompt,
    seed,
    device,
    dtype,
    region: str,
    prompt_amplify: bool,
    **kwargs,
):
    base_dir = default_sd15_base_dir()
    if base_dir is None:
        raise FileNotFoundError(
            "SD1.5 base dir not found. Set FACEGS_SD15_BASE_LOCAL_DIR or "
            "install stable-diffusion-v1-5/stable-diffusion-v1-5 (see "
            "scripts/download_facegs_edit_models.py)."
        )
    cn_dir = default_inpaint_controlnet_dir()
    if cn_dir is None:
        raise FileNotFoundError(
            "ControlNet-Inpaint (control_v11p_sd15_inpaint) not found. "
            "Set FACEGS_CONTROLNET_INPAINT_LOCAL_DIR."
        )
    pos, neg = amplify(
        prompt, region=region, mode=EDITOR_MODE_INPAINT, enable=prompt_amplify
    )
    arr, mode = run_sd15_controlnet_classic_inpaint(
        image_rgb=image_rgb,
        mask01=mask01,
        prompt=pos,
        sd15_base_dir=base_dir,
        controlnet_dir=cn_dir,
        device=device,
        dtype=dtype,
        seed=int(seed),
        negative_prompt=neg,
    )
    return arr, mode


def anchor_view_controlnet_inpaint_sd15(
    spec: EditSpec,
    canonical: Dict[str, Any],
    pipeline: Any,
):
    return run_anchor_view_pipeline(
        spec=spec,
        canonical=canonical,
        pipeline=pipeline,
        editor_fn=_editor_fn,
        # No external control image needed; the helper builds the
        # inpaint conditioning internally from (image, mask).
        control_provider=None,
        native_res=SD15_NATIVE_RES,
        backend_name="anchor_view_controlnet_inpaint_sd15",
        editor_mode_label=EDITOR_MODE_INPAINT,
        editor_extra={
            "region": spec.region_name,
            "prompt_amplify": bool(spec.prompt_amplify),
        },
    )


_register(
    "anchor_view_controlnet_inpaint_sd15",
    anchor_view_controlnet_inpaint_sd15,
)
