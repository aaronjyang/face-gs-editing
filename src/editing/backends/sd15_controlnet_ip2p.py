"""Shared SD1.5 ControlNet-IP2P helper (GaussianEditor "Edit" path).

This is the diffusers analog of GaussianEditor's
``ControlNet-Pix2Pix`` mode (its
``threestudio/models/guidance/controlnet_guidance.py`` with
``control_type="p2p"``):

* Backbone: ``SG161222/Realistic_Vision_V2.0`` (a SD1.5 photoreal
  finetune) -- preferred when present locally.
* ControlNet: ``lllyasviel/control_v11e_sd15_ip2p`` (a ControlNet
  *trained* on InstructPix2Pix-style edit pairs; it expects the
  source RGB as the control image and an imperative instruction as
  the text prompt).
* Pipeline: :class:`StableDiffusionControlNetImg2ImgPipeline` -- this
  is the cleanest diffusers expression of GE's
  ``encode_images -> add_noise(t) -> ControlNet-guided denoise``
  loop. ``image`` and ``control_image`` are both the rendered
  face RGB.

Defaults mirror the GaussianEditor config:

* ``guidance_scale = 9.0`` (text classifier-free guidance)
* ``controlnet_conditioning_scale = 0.65`` for direct image editing.
  GE's ``condition_scale=1.5`` is useful as a 3D optimization guidance
  signal, but in a one-shot img2img call it over-preserves the source RGB
  and tends to produce red-tinted under-edits for full-face clown makeup.
* ``num_inference_steps = 40``
* ``strength = 0.95`` so the editor has enough latitude to repaint the
  whole face instead of only adding high-saturation red accents.

We use the DDIM scheduler (matches GE) instead of EulerAncestral
because the ControlNet-IP2P checkpoint was trained / evaluated with
DDIM and the GE config explicitly switches to DDIM.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from src.editing.backends.sdxl_inpaint import DEFAULT_NEGATIVE_PROMPT
from src.editing.backends.model_paths import existing_model_dir


SD15_NATIVE_RES = 512
DEFAULT_NUM_INFERENCE_STEPS = 40
DEFAULT_GUIDANCE_SCALE = 9.0
DEFAULT_CONDITIONING_SCALE = 0.65
DEFAULT_STRENGTH = 0.95


def default_realistic_vision_dir() -> Optional[str]:
    """Resolve the Realistic Vision V2 backbone directory.

    Falls back to ``stable-diffusion-v1-5`` (the install we already
    have) when Realistic Vision is not present, so the backend keeps
    working even if the photoreal finetune cannot be downloaded; only
    the photoreal quality bump is lost.
    """
    rv = existing_model_dir(
        "Realistic_Vision_V2.0",
        env_var="FACEGS_REALISTIC_VISION_LOCAL_DIR",
    )
    if rv is not None:
        return rv
    return existing_model_dir(
        "stable-diffusion-v1-5",
        env_var="FACEGS_SD15_BASE_LOCAL_DIR",
    )


def default_ip2p_controlnet_dir() -> Optional[str]:
    """Resolve the ControlNet-IP2P (`control_v11e_sd15_ip2p`) directory."""
    return existing_model_dir(
        "control_v11e_sd15_ip2p",
        env_var="FACEGS_CONTROLNET_IP2P_LOCAL_DIR",
    )


def run_sd15_controlnet_ip2p(
    *,
    image_rgb: np.ndarray,
    prompt: str,
    sd15_base_dir: str,
    controlnet_dir: str,
    control_image_rgb: Optional[np.ndarray] = None,
    device: str = "cuda",
    dtype: str = "float16",
    seed: int = 42,
    num_inference_steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    strength: Optional[float] = None,
    controlnet_conditioning_scale: Optional[float] = None,
    negative_prompt: str = "",
) -> Tuple[np.ndarray, str]:
    """Run a single ControlNet-IP2P pass at 512x512.

    ``control_image_rgb`` defaults to ``image_rgb`` for the original GE
    ControlNet-Pix2Pix recipe. Anchor-view callers may pass the full
    rendered-face crop as control while using a different source crop,
    which keeps context when target-only rendering is enabled for
    diagnostics.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
        raise ValueError(f"image_rgb must be HxWx3, got {image_rgb.shape}.")
    if image_rgb.shape[:2] != (SD15_NATIVE_RES, SD15_NATIVE_RES):
        raise ValueError(
            f"run_sd15_controlnet_ip2p expects {SD15_NATIVE_RES}x"
            f"{SD15_NATIVE_RES} input; got {image_rgb.shape[:2]}."
        )
    if control_image_rgb is None:
        control_image_rgb = image_rgb
    if control_image_rgb.ndim != 3 or control_image_rgb.shape[-1] != 3:
        raise ValueError(
            f"control_image_rgb must be HxWx3, got {control_image_rgb.shape}."
        )
    if control_image_rgb.shape[:2] != (SD15_NATIVE_RES, SD15_NATIVE_RES):
        raise ValueError(
            f"run_sd15_controlnet_ip2p expects {SD15_NATIVE_RES}x"
            f"{SD15_NATIVE_RES} control input; got {control_image_rgb.shape[:2]}."
        )
    if not Path(sd15_base_dir).is_dir():
        raise FileNotFoundError(f"SD1.5 base dir does not exist: {sd15_base_dir}")
    if not Path(controlnet_dir).is_dir():
        raise FileNotFoundError(
            f"ControlNet-IP2P dir does not exist: {controlnet_dir}"
        )

    import torch
    from diffusers import (
        ControlNetModel,
        DDIMScheduler,
        StableDiffusionControlNetImg2ImgPipeline,
    )

    if num_inference_steps is None:
        num_inference_steps = int(
            os.environ.get("FACEGS_CN_IP2P_STEPS", DEFAULT_NUM_INFERENCE_STEPS)
        )
    if guidance_scale is None:
        guidance_scale = float(
            os.environ.get("FACEGS_CN_IP2P_GUIDANCE", DEFAULT_GUIDANCE_SCALE)
        )
    if strength is None:
        strength = float(os.environ.get("FACEGS_CN_IP2P_STRENGTH", DEFAULT_STRENGTH))
    if controlnet_conditioning_scale is None:
        controlnet_conditioning_scale = float(
            os.environ.get(
                "FACEGS_CN_IP2P_COND_SCALE", DEFAULT_CONDITIONING_SCALE
            )
        )

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(dtype, torch.float16)

    controlnet = ControlNetModel.from_pretrained(
        controlnet_dir,
        torch_dtype=torch_dtype,
        local_files_only=True,
    )

    from_pretrained_kwargs = dict(
        controlnet=controlnet,
        torch_dtype=torch_dtype,
        local_files_only=True,
        safety_checker=None,
    )
    # Realistic Vision V2 ships .bin only (no .safetensors); the
    # canonical SD1.5 mirror ships .fp16.safetensors. ``variant="fp16"``
    # is needed for the latter under fp16; harmless when the dir has no
    # variant suffix because diffusers will fall back to the base name.
    base_dirname = Path(sd15_base_dir).name
    if dtype == "float16" and base_dirname == "stable-diffusion-v1-5":
        from_pretrained_kwargs["variant"] = "fp16"

    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        sd15_base_dir, **from_pretrained_kwargs
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)

    full_negative = DEFAULT_NEGATIVE_PROMPT
    if negative_prompt and negative_prompt.strip():
        full_negative = f"{DEFAULT_NEGATIVE_PROMPT}, {negative_prompt.strip()}"

    gen = torch.Generator(device=device).manual_seed(int(seed))
    src = Image.fromarray(image_rgb)
    control = Image.fromarray(control_image_rgb)
    result = pipe(
        prompt=prompt,
        negative_prompt=full_negative,
        image=src,
        control_image=control,
        strength=float(strength),
        guidance_scale=float(guidance_scale),
        num_inference_steps=int(num_inference_steps),
        controlnet_conditioning_scale=float(controlnet_conditioning_scale),
        generator=gen,
    ).images[0]
    arr = np.asarray(result.convert("RGB"), dtype=np.uint8)
    return arr, "sd15_controlnet_ip2p"
