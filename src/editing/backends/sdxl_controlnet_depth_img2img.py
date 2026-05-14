"""SDXL + ControlNet-Depth Img2Img helper.

Counterpart to :mod:`sdxl_controlnet_depth_inpaint`, but uses
``StableDiffusionXLControlNetImg2ImgPipeline`` so the canonical mask is
not consumed by diffusion (it later acts as a write-gate only).

Defaults:
  * 1024x1024 native resolution.
  * DPMSolverMultistep scheduler.
  * 60 inference steps.
  * CFG 8.0.
  * strength 0.85.
  * controlnet_conditioning_scale 0.5 (lower than the inpaint
    counterpart's 0.7 because img2img already grants more freedom).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from src.editing.backends.sdxl_inpaint import DEFAULT_NEGATIVE_PROMPT


SDXL_NATIVE_RES = 1024
DEFAULT_NUM_INFERENCE_STEPS = 60
DEFAULT_GUIDANCE_SCALE = 8.0
DEFAULT_STRENGTH = 0.85
DEFAULT_CONDITIONING_SCALE = 0.5


def default_sdxl_base_dir() -> Optional[str]:
    """Reuse the SDXL img2img dir resolver."""
    from src.editing.backends.sdxl_img2img import default_sdxl_base_dir as _resolver

    return _resolver()


def run_sdxl_controlnet_depth_img2img(
    *,
    image_rgb: np.ndarray,
    control_image_rgb: np.ndarray,
    prompt: str,
    sdxl_base_dir: str,
    controlnet_dir: str,
    device: str = "cuda",
    dtype: str = "float16",
    seed: int = 42,
    num_inference_steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    strength: Optional[float] = None,
    controlnet_conditioning_scale: Optional[float] = None,
    negative_prompt: str = "",
) -> Tuple[np.ndarray, str]:
    """Run SDXL + ControlNet-Depth img2img pass at 1024x1024."""
    if image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
        raise ValueError(f"image_rgb must be HxWx3, got {image_rgb.shape}.")
    if image_rgb.shape[:2] != (SDXL_NATIVE_RES, SDXL_NATIVE_RES):
        raise ValueError(
            f"run_sdxl_controlnet_depth_img2img expects {SDXL_NATIVE_RES}x"
            f"{SDXL_NATIVE_RES} input; got {image_rgb.shape[:2]}."
        )
    if control_image_rgb.shape != image_rgb.shape:
        raise ValueError(
            f"control_image_rgb shape {control_image_rgb.shape} != "
            f"image_rgb {image_rgb.shape}."
        )
    if not Path(sdxl_base_dir).is_dir():
        raise FileNotFoundError(f"SDXL base dir does not exist: {sdxl_base_dir}")
    if not Path(controlnet_dir).is_dir():
        raise FileNotFoundError(f"ControlNet dir does not exist: {controlnet_dir}")

    import torch
    from diffusers import (
        ControlNetModel,
        DPMSolverMultistepScheduler,
        StableDiffusionXLControlNetImg2ImgPipeline,
    )

    if num_inference_steps is None:
        num_inference_steps = int(
            os.environ.get("FACEGS_SDXLCN_I2I_STEPS", DEFAULT_NUM_INFERENCE_STEPS)
        )
    if guidance_scale is None:
        guidance_scale = float(
            os.environ.get("FACEGS_SDXLCN_I2I_GUIDANCE", DEFAULT_GUIDANCE_SCALE)
        )
    if strength is None:
        strength = float(
            os.environ.get("FACEGS_SDXLCN_I2I_STRENGTH", DEFAULT_STRENGTH)
        )
    if controlnet_conditioning_scale is None:
        controlnet_conditioning_scale = float(
            os.environ.get(
                "FACEGS_SDXLCN_I2I_COND_SCALE", DEFAULT_CONDITIONING_SCALE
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
    pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
        sdxl_base_dir,
        controlnet=controlnet,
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
        control_image=Image.fromarray(control_image_rgb),
        strength=float(strength),
        guidance_scale=float(guidance_scale),
        num_inference_steps=int(num_inference_steps),
        controlnet_conditioning_scale=float(controlnet_conditioning_scale),
        generator=gen,
    ).images[0]
    arr = np.asarray(result.convert("RGB"), dtype=np.uint8)
    return arr, "sdxl_controlnet_depth_img2img"
