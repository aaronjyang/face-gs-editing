"""Shared SD1.5 ControlNet Img2Img helper.

Used by NormalBAE, Depth 1.1, and ControlNet++ Depth img2img backends.
Mirrors :mod:`sd15_controlnet_inpaint` but uses
``StableDiffusionControlNetImg2ImgPipeline``: the canonical mask is
not an input here, only a writeback gate later.

Defaults follow the upgrade plan: 512x512, UniPC scheduler, 20 steps,
CFG 7.5, controlnet_conditioning_scale 0.6 (down from inpaint's 1.0
because img2img already gives the model more freedom and we don't
want the structural ControlNet term to over-constrain the color
change).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from src.editing.backends.model_paths import model_root
from src.editing.backends.sd15_controlnet_inpaint import default_sd15_inpaint_dir  # noqa: F401
from src.editing.backends.sdxl_inpaint import DEFAULT_NEGATIVE_PROMPT


# See diffusers issue #6101: ``controlnet_conditioning_scale`` should
# stay around 0.5 so the prompt's color signal is not crushed by the
# structural ControlNet term. ``strength=0.85`` is the documented
# img2img default for "moderate but visible" change. EulerAncestral
# scheduler is the community fix for SD1.5 quality.
SD15_NATIVE_RES = 512
DEFAULT_NUM_INFERENCE_STEPS = 30
DEFAULT_GUIDANCE_SCALE = 7.5
DEFAULT_STRENGTH = 0.85
DEFAULT_CONDITIONING_SCALE = 0.5


def default_sd15_base_dir() -> Optional[str]:
    """SD1.5 base (non-inpaint) backbone dir suitable for img2img.

    ``Realistic_Vision_V2.0`` is preferred when present because it is
    the complete photoreal SD1.5 backbone we use for face edits. The
    official community mirror is a fallback only when it has the required
    UNet/VAE weights.
    The inpaint UNet is *not* a valid fallback for
    ``StableDiffusionControlNetImg2ImgPipeline`` because its
    ``conv_in`` has 9 input channels, but we keep the path here only
    so error messages can mention it.
    """
    env = os.environ.get("FACEGS_SD15_BASE_LOCAL_DIR")
    if env and Path(env).is_dir():
        return env
    root = model_root()
    for candidate in (
        root / "Realistic_Vision_V2.0",
        root / "stable-diffusion-v1-5",
    ):
        if (
            candidate.is_dir()
            and (candidate / "unet" / "diffusion_pytorch_model.bin").is_file()
            and (candidate / "vae" / "diffusion_pytorch_model.bin").is_file()
        ):
            return str(candidate)
        if (
            candidate.is_dir()
            and (candidate / "unet" / "diffusion_pytorch_model.safetensors").is_file()
            and (candidate / "vae" / "diffusion_pytorch_model.safetensors").is_file()
        ):
            return str(candidate)
    return None


def run_sd15_controlnet_img2img(
    *,
    image_rgb: np.ndarray,
    control_image_rgb: np.ndarray,
    prompt: str,
    sd15_base_dir: str,
    controlnet_dir: str,
    controlnet_safetensors: Optional[str] = None,
    device: str = "cuda",
    dtype: str = "float16",
    seed: int = 42,
    num_inference_steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    strength: Optional[float] = None,
    controlnet_conditioning_scale: Optional[float] = None,
    negative_prompt: str = "",
) -> Tuple[np.ndarray, str]:
    """Run a single SD1.5 ControlNet img2img pass at 512x512."""
    if image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
        raise ValueError(f"image_rgb must be HxWx3, got {image_rgb.shape}.")
    if image_rgb.shape[:2] != (SD15_NATIVE_RES, SD15_NATIVE_RES):
        raise ValueError(
            f"run_sd15_controlnet_img2img expects {SD15_NATIVE_RES}x"
            f"{SD15_NATIVE_RES} input; got {image_rgb.shape[:2]}."
        )
    if control_image_rgb.shape != image_rgb.shape:
        raise ValueError(
            f"control_image_rgb shape {control_image_rgb.shape} != "
            f"image_rgb {image_rgb.shape}."
        )
    if not Path(sd15_base_dir).is_dir():
        raise FileNotFoundError(f"SD1.5 base dir does not exist: {sd15_base_dir}")
    if not Path(controlnet_dir).is_dir():
        raise FileNotFoundError(f"ControlNet dir does not exist: {controlnet_dir}")
    if controlnet_safetensors is not None and not Path(controlnet_safetensors).is_file():
        raise FileNotFoundError(
            f"controlnet_safetensors does not exist: {controlnet_safetensors}"
        )

    import torch
    from diffusers import (
        ControlNetModel,
        EulerAncestralDiscreteScheduler,
        StableDiffusionControlNetImg2ImgPipeline,
    )

    if num_inference_steps is None:
        num_inference_steps = int(
            os.environ.get("FACEGS_SD15CN_I2I_STEPS", DEFAULT_NUM_INFERENCE_STEPS)
        )
    if guidance_scale is None:
        guidance_scale = float(
            os.environ.get("FACEGS_SD15CN_I2I_GUIDANCE", DEFAULT_GUIDANCE_SCALE)
        )
    if strength is None:
        strength = float(os.environ.get("FACEGS_SD15CN_I2I_STRENGTH", DEFAULT_STRENGTH))
    if controlnet_conditioning_scale is None:
        controlnet_conditioning_scale = float(
            os.environ.get(
                "FACEGS_SD15CN_I2I_COND_SCALE", DEFAULT_CONDITIONING_SCALE
            )
        )

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(dtype, torch.float16)

    if controlnet_safetensors is not None:
        controlnet = ControlNetModel.from_single_file(
            controlnet_safetensors,
            config=controlnet_dir,
            torch_dtype=torch_dtype,
            local_files_only=True,
        )
    else:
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
    if dtype == "float16":
        from_pretrained_kwargs["variant"] = "fp16"
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        sd15_base_dir, **from_pretrained_kwargs
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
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
    return arr, "sd15_controlnet_img2img"
