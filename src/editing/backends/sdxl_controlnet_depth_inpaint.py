"""SDXL ControlNet-Depth inpaint helper.

Wraps ``StableDiffusionXLControlNetInpaintPipeline`` from diffusers with
the project defaults that align with the SDXL inpaint helper:

* 1024x1024 native resolution.
* DPMSolverMultistep scheduler.
* 60 inference steps.
* CFG 8.0.
* ControlNet conditioning scale 0.7 (lower than SD1.5 because SDXL's
  default conditioning is already quite strict; the diffusers community
  port recommends 0.5-0.7 for inpainting).

Like the SDXL helper, no IP-Adapter is loaded.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from src.editing.backends.model_paths import existing_model_dir
from src.editing.backends.sdxl_inpaint import DEFAULT_NEGATIVE_PROMPT


# Settings cross-referenced against the official diffusers
# ``StableDiffusionXLControlNetInpaintPipeline`` example and the
# canonical recolor settings from diffusers issue #6101. The geometric
# ControlNet-Depth-SDXL signal is already strong; conditioning at 0.5
# stops it from overriding the prompt's color, and ``strength=0.999``
# gives the inpaint backbone room to actually re-color rather than
# blend skin tones into the masked region.
SDXL_NATIVE_RES = 1024
DEFAULT_NUM_INFERENCE_STEPS = 50
DEFAULT_GUIDANCE_SCALE = 7.5
DEFAULT_STRENGTH = 0.999
DEFAULT_CONDITIONING_SCALE = 0.5


def default_sdxl_controlnet_depth_dir() -> Optional[str]:
    """Resolve the diffusers SDXL Depth ControlNet repo dir."""
    return existing_model_dir(
        "controlnet-depth-sdxl-1.0",
        env_var="FACEGS_SDXL_CONTROLNET_DEPTH_LOCAL_DIR",
    )


def run_sdxl_controlnet_depth_inpaint(
    *,
    image_rgb: np.ndarray,
    mask01: np.ndarray,
    control_image_rgb: np.ndarray,
    prompt: str,
    sdxl_inpaint_dir: str,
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
    """Run a single SDXL ControlNet-Depth inpaint pass at 1024x1024."""
    if image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
        raise ValueError(f"image_rgb must be HxWx3, got {image_rgb.shape}.")
    if image_rgb.shape[:2] != (SDXL_NATIVE_RES, SDXL_NATIVE_RES):
        raise ValueError(
            f"run_sdxl_controlnet_depth_inpaint expects {SDXL_NATIVE_RES}x{SDXL_NATIVE_RES} inputs; "
            f"got {image_rgb.shape[:2]}. Resize at the call site."
        )
    if mask01.shape != image_rgb.shape[:2]:
        raise ValueError(
            f"mask01 shape {mask01.shape} does not match image_rgb {image_rgb.shape[:2]}."
        )
    if control_image_rgb.shape != image_rgb.shape:
        raise ValueError(
            f"control_image_rgb shape {control_image_rgb.shape} != image_rgb {image_rgb.shape}."
        )
    if not Path(sdxl_inpaint_dir).is_dir():
        raise FileNotFoundError(f"SDXL inpaint dir does not exist: {sdxl_inpaint_dir}")
    if not Path(controlnet_dir).is_dir():
        raise FileNotFoundError(f"ControlNet dir does not exist: {controlnet_dir}")

    import torch
    from diffusers import (
        ControlNetModel,
        DPMSolverMultistepScheduler,
        StableDiffusionXLControlNetInpaintPipeline,
    )

    if num_inference_steps is None:
        num_inference_steps = int(
            os.environ.get("FACEGS_SDXLCN_STEPS", DEFAULT_NUM_INFERENCE_STEPS)
        )
    if guidance_scale is None:
        guidance_scale = float(
            os.environ.get("FACEGS_SDXLCN_GUIDANCE", DEFAULT_GUIDANCE_SCALE)
        )
    if strength is None:
        strength = float(os.environ.get("FACEGS_SDXLCN_STRENGTH", DEFAULT_STRENGTH))
    if controlnet_conditioning_scale is None:
        controlnet_conditioning_scale = float(
            os.environ.get("FACEGS_SDXLCN_COND_SCALE", DEFAULT_CONDITIONING_SCALE)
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
    pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
        sdxl_inpaint_dir,
        controlnet=controlnet,
        torch_dtype=torch_dtype,
        local_files_only=True,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)

    full_negative = DEFAULT_NEGATIVE_PROMPT
    if negative_prompt and negative_prompt.strip():
        full_negative = f"{DEFAULT_NEGATIVE_PROMPT}, {negative_prompt.strip()}"

    mask_u8 = (np.clip(mask01, 0.0, 1.0) * 255.0).astype(np.uint8)
    gen = torch.Generator(device=device).manual_seed(int(seed))

    result = pipe(
        prompt=prompt,
        negative_prompt=full_negative,
        image=Image.fromarray(image_rgb),
        mask_image=Image.fromarray(mask_u8),
        control_image=Image.fromarray(control_image_rgb),
        strength=float(strength),
        guidance_scale=float(guidance_scale),
        num_inference_steps=int(num_inference_steps),
        controlnet_conditioning_scale=float(controlnet_conditioning_scale),
        generator=gen,
    ).images[0]
    arr = np.asarray(result.convert("RGB"), dtype=np.uint8)
    mode = "sdxl_controlnet_depth_inpaint"
    return arr, mode
