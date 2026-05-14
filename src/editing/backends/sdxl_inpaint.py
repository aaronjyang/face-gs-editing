"""SDXL inpaint helper used by the anchor-view diffusion editor.

This is a thin wrapper around ``StableDiffusionXLInpaintPipeline`` with
two project-specific decisions baked in:

1. **No IP-Adapter by default.** The deep-research report identifies the
   IP-Adapter Face cascade as a major source of edit suppression: the
   adapter pulls the inpainted region back toward the unedited face.
   For region-localised edits (lipstick, blush, mustache, ...) this is
   actively wrong because the edit IS the change we want. We expose
   ``disable_ip_adapter`` and default it to ``True`` so the helper does
   not even look at adapter weights unless the caller asks for it.

2. **A single hardcoded negative prompt.** Hand-written EditSpecs
   should not have to reinvent SDXL's standard negative prompt. The
   helper composes ``DEFAULT_NEGATIVE_PROMPT`` with whatever extra
   negatives the caller supplies (``negative_prompt`` argument).

The pipeline is pinned to 1024x1024 internally because SDXL is native
at that resolution; the caller is responsible for resizing crops to
1024x1024 before calling and resizing the result back if needed.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from src.editing.backends.model_paths import existing_model_dir


DEFAULT_NEGATIVE_PROMPT = (
    "cartoon, painting, illustration, anime, sketch, drawing, "
    "blurry, low quality, jpeg artifacts, oversaturated, "
    "distorted face, deformed face, disfigured, bad anatomy, "
    "extra eyes, extra mouth, double face, plastic skin, waxy skin"
)


# Tuned defaults that move SDXL out of the "barely visible tinting"
# regime that 28 steps + cfg 7.5 + the default scheduler produced. See
# deep-research-report Section 7 (Phase D anchor-view editor) and the
# SDXL inpaint cookbook.
DEFAULT_NUM_INFERENCE_STEPS = 60
DEFAULT_GUIDANCE_SCALE = 8.0
DEFAULT_STRENGTH = 0.96


def run_sdxl_inpaint(
    *,
    image_rgb: np.ndarray,
    mask01: np.ndarray,
    prompt: str,
    model_dir: str,
    device: str = "cuda",
    dtype: str = "float16",
    seed: int = 42,
    num_inference_steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    strength: Optional[float] = None,
    negative_prompt: str = "",
    disable_ip_adapter: bool = True,
) -> Tuple[np.ndarray, str]:
    """Run a single SDXL inpaint pass.

    Args:
        image_rgb: ``[1024, 1024, 3]`` uint8. Caller resizes if needed.
        mask01: ``[1024, 1024]`` float in [0, 1]; >0.5 means "inpaint here".
        prompt: positive prompt, fed verbatim from the EditSpec.
        model_dir: path to the SDXL inpaint model.
        device: torch device string.
        dtype: ``"float16" | "bfloat16" | "float32"``.
        seed: torch generator seed.
        num_inference_steps: SDXL diffusion steps.
        guidance_scale: classifier-free guidance scale.
        strength: noise strength; high values give the model freedom to
            change the masked area, low values keep it close to the input.
        negative_prompt: extra negatives, appended to
            ``DEFAULT_NEGATIVE_PROMPT``.
        disable_ip_adapter: when True (default), the helper does not load
            any IP-Adapter weights. Identity preservation is left to the
            unedited surrounding face the inpainter sees as conditioning.

    Returns:
        Tuple of ``(rgb_out_uint8, mode)`` where ``mode`` is a short
        diagnostic string ("sdxl_inpaint" or "sdxl_inpaint_ip_adapter").
    """
    if image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
        raise ValueError(f"image_rgb must be HxWx3, got {image_rgb.shape}.")
    if mask01.shape != image_rgb.shape[:2]:
        raise ValueError(
            f"mask01 shape {mask01.shape} does not match image_rgb {image_rgb.shape[:2]}."
        )
    if image_rgb.shape[0] != 1024 or image_rgb.shape[1] != 1024:
        raise ValueError(
            "run_sdxl_inpaint expects 1024x1024 inputs (SDXL native). "
            f"Got {image_rgb.shape[:2]}; resize at the call site."
        )
    if not Path(model_dir).is_dir():
        raise FileNotFoundError(f"SDXL inpaint model dir does not exist: {model_dir}")

    import torch
    from diffusers import DPMSolverMultistepScheduler
    from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_inpaint import (
        StableDiffusionXLInpaintPipeline,
    )

    # Resolve hyperparameters: explicit arg > env override > project default.
    if num_inference_steps is None:
        num_inference_steps = int(
            os.environ.get("FACEGS_SDXL_STEPS", DEFAULT_NUM_INFERENCE_STEPS)
        )
    if guidance_scale is None:
        guidance_scale = float(
            os.environ.get("FACEGS_SDXL_GUIDANCE", DEFAULT_GUIDANCE_SCALE)
        )
    if strength is None:
        strength = float(os.environ.get("FACEGS_SDXL_STRENGTH", DEFAULT_STRENGTH))

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(dtype, torch.float16)

    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        model_dir,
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

    mode = "sdxl_inpaint"
    if not disable_ip_adapter:
        # The adapter cascade is a deliberate opt-in; the helper does not
        # try to discover or load anything by default. Callers that want
        # it must monkey-patch ``pipe`` themselves before this function.
        mode = "sdxl_inpaint_ip_adapter"

    result = pipe(
        prompt=prompt,
        negative_prompt=full_negative,
        image=Image.fromarray(image_rgb),
        mask_image=Image.fromarray(mask_u8),
        strength=float(strength),
        guidance_scale=float(guidance_scale),
        num_inference_steps=int(num_inference_steps),
        generator=gen,
    ).images[0]
    arr = np.asarray(result.convert("RGB"), dtype=np.uint8)
    return arr, mode


def default_sdxl_inpaint_dir(env_value: Optional[str] = None) -> Optional[str]:
    """Resolve the SDXL inpaint model dir from env / canonical install path."""
    import os

    if env_value and Path(env_value).is_dir():
        return env_value
    env = os.environ.get("FACEGS_SDXL_INPAINT_LOCAL_DIR")
    if env and Path(env).is_dir():
        return env
    return existing_model_dir("sdxl-1.0-inpainting")
