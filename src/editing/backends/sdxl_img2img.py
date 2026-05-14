"""SDXL Img2Img helper.

Mirrors :mod:`src.editing.backends.sdxl_inpaint` but uses
``StableDiffusionXLImg2ImgPipeline`` so the canonical mask is **not**
fed to the diffusion model. The mask becomes a write-gate only at UV
deposition; this lets the diffusion model see the unmasked target ROI
as the init image and produces bolder color/texture changes.

Defaults follow the comprehensive editing upgrade plan:
  * 1024x1024 native resolution (caller resizes the crop).
  * DPMSolverMultistep scheduler.
  * 60 inference steps.
  * CFG 8.0.
  * strength 0.85 (bumped from inpaint 0.96 because img2img with
    masking-after gives the model more freedom; we want medium-high
    not maximum).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from src.editing.backends.model_paths import existing_model_dir
from src.editing.backends.sdxl_inpaint import DEFAULT_NEGATIVE_PROMPT


SDXL_NATIVE_RES = 1024
DEFAULT_NUM_INFERENCE_STEPS = 60
DEFAULT_GUIDANCE_SCALE = 8.0
DEFAULT_STRENGTH = 0.85


def default_sdxl_base_dir() -> Optional[str]:
    """Resolve the SDXL base / inpaint dir suitable for img2img.

    SDXL inpaint and base differ only in their UNet conditioning; the
    img2img pipeline can use either checkpoint. We prefer an installed
    base ``stable-diffusion-xl-base-1.0`` snapshot; fall back to the
    inpaint dir we already pin via ``FACEGS_SDXL_INPAINT_LOCAL_DIR``.
    """
    env = os.environ.get("FACEGS_SDXL_BASE_LOCAL_DIR") or os.environ.get(
        "FACEGS_SDXL_INPAINT_LOCAL_DIR"
    )
    if env and Path(env).is_dir():
        return env
    for dirname in ("stable-diffusion-xl-base-1.0", "sdxl-1.0-inpainting"):
        candidate = existing_model_dir(dirname)
        if candidate is not None:
            return candidate
    return None


def run_sdxl_img2img(
    *,
    image_rgb: np.ndarray,
    prompt: str,
    model_dir: str,
    device: str = "cuda",
    dtype: str = "float16",
    seed: int = 42,
    num_inference_steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    strength: Optional[float] = None,
    negative_prompt: str = "",
) -> Tuple[np.ndarray, str]:
    """Run SDXL Img2Img on a 1024x1024 init image. No mask input."""
    if image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
        raise ValueError(f"image_rgb must be HxWx3, got {image_rgb.shape}.")
    if image_rgb.shape[:2] != (SDXL_NATIVE_RES, SDXL_NATIVE_RES):
        raise ValueError(
            f"run_sdxl_img2img expects {SDXL_NATIVE_RES}x{SDXL_NATIVE_RES} input; "
            f"got {image_rgb.shape[:2]}."
        )
    if not Path(model_dir).is_dir():
        raise FileNotFoundError(f"SDXL model dir does not exist: {model_dir}")

    import torch
    from diffusers import (
        DPMSolverMultistepScheduler,
        StableDiffusionXLImg2ImgPipeline,
    )

    if num_inference_steps is None:
        num_inference_steps = int(
            os.environ.get("FACEGS_SDXL_I2I_STEPS", DEFAULT_NUM_INFERENCE_STEPS)
        )
    if guidance_scale is None:
        guidance_scale = float(
            os.environ.get("FACEGS_SDXL_I2I_GUIDANCE", DEFAULT_GUIDANCE_SCALE)
        )
    if strength is None:
        strength = float(os.environ.get("FACEGS_SDXL_I2I_STRENGTH", DEFAULT_STRENGTH))

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(dtype, torch.float16)

    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        model_dir,
        torch_dtype=torch_dtype,
        local_files_only=True,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)

    full_negative = DEFAULT_NEGATIVE_PROMPT
    if negative_prompt and negative_prompt.strip():
        full_negative = f"{DEFAULT_NEGATIVE_PROMPT}, {negative_prompt.strip()}"

    gen = torch.Generator(device=device).manual_seed(int(seed))
    result = pipe(
        prompt=prompt,
        negative_prompt=full_negative,
        image=Image.fromarray(image_rgb),
        strength=float(strength),
        guidance_scale=float(guidance_scale),
        num_inference_steps=int(num_inference_steps),
        generator=gen,
    ).images[0]
    arr = np.asarray(result.convert("RGB"), dtype=np.uint8)
    return arr, "sdxl_img2img"
