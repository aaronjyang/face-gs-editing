"""Anchor-view editor: ControlNet-IP2P (GaussianEditor "Edit" path).

Combines three ingredients:
- Stable Diffusion v1.5 community fine-tune ``Realistic_Vision_V2.0``
  as the base diffusion model;
- the ``control_v11e_sd15_ip2p`` ControlNet adapter that conditions
  SD1.5 on InstructPix2Pix-style imperative prompts;
- ControlNet's standard image-conditioning pathway (Zhang et al., 2023)
  with the rendered face itself supplied as the control image.

This is the exact model stack GaussianEditor (Chen et al., 2024) loads
for its ``ControlNet-Pix2Pix`` mode; FaceGS imports it as a "single-view
edit" component, then back-projects the result into canonical UV via
:func:`src.editing.runtime.view_to_uv.project_view_delta_to_uv` instead
of running SDS in 3DGS space.

The prompt amplifier (:mod:`._prompt_templates`) rewrites the spec
prompt into IP2P imperative form (``"Add a red clown nose"``) because
the ControlNet was trained on instruction-style captions; declarative
phrasing under-fires.

References (see ``THIRD_PARTY_NOTICES.md``):
- Stable Diffusion / LDM (Rombach et al., CVPR 2022).
- InstructPix2Pix (Brooks et al., CVPR 2023).
- ControlNet (Zhang et al., ICCV 2023).
- GaussianEditor (Chen et al., CVPR 2024) - model-combination reference.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from src.editing.backends._anchor_view_runner import (
    EDITOR_MODE_IMG2IMG,
    run_anchor_view_pipeline,
)
from src.editing.backends._prompt_templates import amplify
from src.editing.backends.editor_backends import _register
from src.editing.backends.sd15_controlnet_ip2p import (
    SD15_NATIVE_RES,
    default_ip2p_controlnet_dir,
    default_realistic_vision_dir,
    run_sd15_controlnet_ip2p,
)
from src.editing.edit_spec import EditSpec


def _control_provider(rendered_full, depth_2d, alpha_2d, K, view_target_mask):
    # ControlNet-IP2P expects the source RGB itself as the control
    # image (matches GE's ``prepare_image_cond`` for control_type="p2p").
    # The runner will crop+resize it to native_res alongside the source.
    return rendered_full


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
    base_dir = default_realistic_vision_dir()
    if base_dir is None:
        raise FileNotFoundError(
            "Realistic Vision V2 / SD1.5 base dir not found. Set "
            "FACEGS_REALISTIC_VISION_LOCAL_DIR or install "
            "SG161222/Realistic_Vision_V2.0 (see "
            "scripts/download_facegs_edit_models.py)."
        )
    cn_dir = default_ip2p_controlnet_dir()
    if cn_dir is None:
        raise FileNotFoundError(
            "ControlNet-IP2P (control_v11e_sd15_ip2p) not found. Set "
            "FACEGS_CONTROLNET_IP2P_LOCAL_DIR."
        )
    pos, neg = amplify(
        prompt,
        region=region,
        # Use the IP2P-imperative template path; img2img inpaint
        # templates would re-emit a declarative form which under-fires
        # the instruction-tuned ControlNet-IP2P.
        mode="ip2p",
        enable=prompt_amplify,
    )
    arr, mode = run_sd15_controlnet_ip2p(
        image_rgb=image_rgb,
        control_image_rgb=control_rgb if control_rgb is not None else image_rgb,
        prompt=pos,
        sd15_base_dir=base_dir,
        controlnet_dir=cn_dir,
        device=device,
        dtype=dtype,
        seed=int(seed),
        negative_prompt=neg,
    )
    return arr, mode


def anchor_view_controlnet_ip2p(
    spec: EditSpec,
    canonical: Dict[str, Any],
    pipeline: Any,
):
    return run_anchor_view_pipeline(
        spec=spec,
        canonical=canonical,
        pipeline=pipeline,
        editor_fn=_editor_fn,
        # We declare a control_provider so the runner renders the
        # rendered RGB into the control slot too. Even though the
        # editor_fn does not consume ``control_rgb`` directly (the
        # helper feeds ``image`` as the control), having the provider
        # set means the runner does the right rendering path.
        control_provider=_control_provider,
        native_res=SD15_NATIVE_RES,
        backend_name="anchor_view_controlnet_ip2p",
        editor_mode_label=EDITOR_MODE_IMG2IMG,
        editor_extra={
            "region": spec.region_name,
            "prompt_amplify": bool(spec.prompt_amplify),
            "preserve_detail": True,
        },
    )


_register("anchor_view_controlnet_ip2p", anchor_view_controlnet_ip2p)
