"""Experimental SDXL InstructPix2Pix anchor-view backend."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from src.editing.backends._anchor_view_runner import (
    EDITOR_MODE_IMG2IMG,
    run_anchor_view_pipeline,
)
from src.editing.backends._prompt_templates import amplify
from src.editing.backends.editor_backends import _register
from src.editing.backends.model_paths import existing_model_dir
from src.editing.edit_spec import EditSpec


SDXL_IP2P_NATIVE_RES = 768


def _default_sdxl_ip2p_dir() -> Optional[str]:
    return existing_model_dir(
        "sdxl-instructpix2pix-768",
        env_var="FACEGS_SDXL_IP2P_LOCAL_DIR",
    )


def _run_sdxl_ip2p(
    image_rgb: np.ndarray,
    prompt: str,
    *,
    seed: int,
    model_dir: str,
    device: str,
    dtype: str,
) -> np.ndarray:
    import torch
    from diffusers import StableDiffusionXLInstructPix2PixPipeline

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(dtype, torch.float16)
    pipe = StableDiffusionXLInstructPix2PixPipeline.from_pretrained(
        model_dir,
        torch_dtype=torch_dtype,
        safety_checker=None,
        local_files_only=True,
    )
    pipe.to(device)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    out = pipe(
        prompt=prompt,
        image=Image.fromarray(image_rgb),
        guidance_scale=float(os.environ.get("FACEGS_SDXL_IP2P_GUIDANCE", "7.5")),
        image_guidance_scale=float(os.environ.get("FACEGS_SDXL_IP2P_IMAGE_GUIDANCE", "1.5")),
        num_inference_steps=int(os.environ.get("FACEGS_SDXL_IP2P_STEPS", "50")),
        generator=gen,
    ).images[0]
    return np.asarray(out.convert("RGB"), dtype=np.uint8)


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
    model_dir = _default_sdxl_ip2p_dir()
    if model_dir is None:
        raise FileNotFoundError(
            "SDXL InstructPix2Pix dir not found. Set FACEGS_SDXL_IP2P_LOCAL_DIR "
            "or run scripts/download_facegs_edit_models.py."
        )
    pos, _ = amplify(prompt, region=region, mode="ip2p", enable=prompt_amplify)
    return (
        _run_sdxl_ip2p(
            image_rgb,
            pos,
            seed=int(seed),
            model_dir=model_dir,
            device=device,
            dtype=dtype,
        ),
        "sdxl_ip2p",
    )


def anchor_view_sdxl_ip2p(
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
        native_res=SDXL_IP2P_NATIVE_RES,
        backend_name="anchor_view_sdxl_ip2p",
        editor_mode_label=EDITOR_MODE_IMG2IMG,
        editor_extra={
            "region": spec.region_name,
            "prompt_amplify": bool(spec.prompt_amplify),
            "preserve_detail": True,
        },
    )


_register("anchor_view_sdxl_ip2p", anchor_view_sdxl_ip2p)
