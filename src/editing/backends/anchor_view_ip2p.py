"""Production anchor-view InstructPix2Pix backend.

This keeps the strong instruction-following behavior of ``ip2p_single_view``
but runs through the shared anchor runner so masks, owner maps, diagnostics,
and primary-plus-fill deposition are available.
"""
from __future__ import annotations

import os
from typing import Any, Dict

from src.editing.backends._anchor_view_runner import (
    EDITOR_MODE_IMG2IMG,
    run_anchor_view_pipeline,
)
from src.editing.backends._prompt_templates import amplify
from src.editing.backends.editor_backends import _register
from src.editing.backends.ip2p_single_view import (
    IP2P_NATIVE_RES,
    _default_ip2p_dir,
    _run_ip2p,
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
    model_dir = _default_ip2p_dir()
    if model_dir is None:
        raise FileNotFoundError(
            "InstructPix2Pix model dir not found. Set FACEGS_IP2P_LOCAL_DIR "
            "or run scripts/download_facegs_edit_models.py."
        )
    pos, _neg_unused = amplify(
        prompt,
        region=region,
        mode="ip2p",
        enable=prompt_amplify,
    )
    edited = _run_ip2p(
        image_rgb,
        pos,
        seed=int(seed),
        model_dir=model_dir,
        device=device,
        dtype=dtype,
        num_inference_steps=int(os.environ.get("FACEGS_IP2P_STEPS", "100")),
        guidance_scale=float(os.environ.get("FACEGS_IP2P_GUIDANCE", "7.5")),
        image_guidance_scale=float(os.environ.get("FACEGS_IP2P_IMAGE_GUIDANCE", "1.5")),
    )
    return edited, "sd15_ip2p"


def anchor_view_ip2p(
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
        native_res=IP2P_NATIVE_RES,
        backend_name="anchor_view_ip2p",
        editor_mode_label=EDITOR_MODE_IMG2IMG,
        editor_extra={
            "region": spec.region_name,
            "prompt_amplify": bool(spec.prompt_amplify),
            "preserve_detail": True,
        },
    )


_register("anchor_view_ip2p", anchor_view_ip2p)
