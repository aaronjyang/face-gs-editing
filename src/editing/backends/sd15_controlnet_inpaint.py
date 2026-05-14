"""Shared SD1.5 ControlNet inpaint helper.

Used by three backends (NormalBAE, Depth 1.1, ControlNet++ Depth) which
all share lllyasviel's recommended settings:

* 512x512 native resolution.
* UniPC scheduler (the README example for face control).
* 20 inference steps.
* CFG (text guidance) 9.0.
* ControlNet conditioning scale 1.0.

The helper does **not** load IP-Adapter weights (the deep research report
identifies adapter cascades as a major cause of edit suppression). The
hardcoded ``DEFAULT_NEGATIVE_PROMPT`` is shared with the SDXL helper so
the negative-side guardrails do not drift between backends.

ControlNet++ depth weights ship as a single ``.safetensors`` checkpoint
without diffusers config; pass the file path via ``controlnet_safetensors``
together with a sibling diffusers ControlNet repo (we reuse
``lllyasviel/control_v11f1p_sd15_depth``'s config).
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from src.editing.backends.model_paths import existing_model_dir
from src.editing.backends.sdxl_inpaint import DEFAULT_NEGATIVE_PROMPT


# Settings cross-referenced against the official diffusers
# ``StableDiffusionControlNetInpaintPipeline`` docstring example and the
# canonical fix in https://github.com/huggingface/diffusers/issues/6101
# (the "Diffusers vs A1111 ControlNet inpaint" thread). The earlier
# defaults (cond_scale=1.0, guidance=9.0, strength implicit-1.0,
# UniPCScheduler) reproduced exactly the failure mode in that issue:
# strong geometric over-conditioning collapsed the prompt's color
# signal and the inpaint backbone (which is biased toward seamless
# skin-tone fills) returned washed-out edits.
SD15_NATIVE_RES = 512
DEFAULT_NUM_INFERENCE_STEPS = 20
DEFAULT_GUIDANCE_SCALE = 7.5
DEFAULT_CONDITIONING_SCALE = 0.5
DEFAULT_STRENGTH = 0.999


def default_sd15_inpaint_dir() -> Optional[str]:
    """Resolve the SD1.5 inpaint backbone directory."""
    return existing_model_dir(
        "stable-diffusion-inpainting",
        env_var="FACEGS_SD15_INPAINT_LOCAL_DIR",
    )


def run_sd15_controlnet_inpaint(
    *,
    image_rgb: np.ndarray,
    mask01: np.ndarray,
    control_image_rgb: np.ndarray,
    prompt: str,
    sd15_inpaint_dir: str,
    controlnet_dir: str,
    controlnet_safetensors: Optional[str] = None,
    device: str = "cuda",
    dtype: str = "float16",
    seed: int = 42,
    num_inference_steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    controlnet_conditioning_scale: Optional[float] = None,
    strength: Optional[float] = None,
    negative_prompt: str = "",
) -> Tuple[np.ndarray, str]:
    """Run a single SD1.5 ControlNet inpaint pass.

    Args:
        image_rgb: ``[H, W, 3]`` uint8 (must be 512x512).
        mask01: ``[H, W]`` float in [0, 1]; >0.5 means "inpaint here".
        control_image_rgb: ``[H, W, 3]`` uint8 conditioning image
            (depth map or normal map). Same shape as ``image_rgb``.
        prompt: positive prompt fed verbatim from the EditSpec.
        sd15_inpaint_dir: SD1.5 inpaint backbone repo dir.
        controlnet_dir: diffusers ControlNet repo dir.
        controlnet_safetensors: optional override .safetensors path
            (e.g. ControlNet++ checkpoint). Loaded via
            ``ControlNetModel.from_single_file`` if provided.
        device: torch device.
        dtype: ``"float16" | "bfloat16" | "float32"``.
        seed: torch generator seed.
        num_inference_steps: defaults to ``DEFAULT_NUM_INFERENCE_STEPS``.
        guidance_scale: defaults to ``DEFAULT_GUIDANCE_SCALE``.
        controlnet_conditioning_scale: defaults to
            ``DEFAULT_CONDITIONING_SCALE``.
        negative_prompt: appended to ``DEFAULT_NEGATIVE_PROMPT``.

    Returns:
        ``(rgb_out_uint8, mode)``.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[-1] != 3:
        raise ValueError(f"image_rgb must be HxWx3, got {image_rgb.shape}.")
    if image_rgb.shape[:2] != (SD15_NATIVE_RES, SD15_NATIVE_RES):
        raise ValueError(
            f"run_sd15_controlnet_inpaint expects {SD15_NATIVE_RES}x{SD15_NATIVE_RES} inputs; "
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
    if not Path(sd15_inpaint_dir).is_dir():
        raise FileNotFoundError(f"SD1.5 inpaint dir does not exist: {sd15_inpaint_dir}")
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
        StableDiffusionControlNetInpaintPipeline,
    )

    if num_inference_steps is None:
        num_inference_steps = int(
            os.environ.get("FACEGS_SD15CN_STEPS", DEFAULT_NUM_INFERENCE_STEPS)
        )
    if guidance_scale is None:
        guidance_scale = float(
            os.environ.get("FACEGS_SD15CN_GUIDANCE", DEFAULT_GUIDANCE_SCALE)
        )
    if controlnet_conditioning_scale is None:
        controlnet_conditioning_scale = float(
            os.environ.get("FACEGS_SD15CN_COND_SCALE", DEFAULT_CONDITIONING_SCALE)
        )
    if strength is None:
        strength = float(os.environ.get("FACEGS_SD15CN_STRENGTH", DEFAULT_STRENGTH))

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(dtype, torch.float16)

    if controlnet_safetensors is not None:
        # ControlNet++ ships a single .safetensors. Load via from_single_file
        # and reuse the sibling diffusers config for the architecture spec.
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

    # The runwayml/stable-diffusion-inpainting repo only ships
    # .fp16.safetensors for the unet/vae/text_encoder, so we must request
    # the fp16 variant when running float16. Older bin-only mirrors are
    # not used; from_pretrained will fall back to whatever's on disk.
    from_pretrained_kwargs = dict(
        controlnet=controlnet,
        torch_dtype=torch_dtype,
        local_files_only=True,
        safety_checker=None,
    )
    if dtype == "float16":
        from_pretrained_kwargs["variant"] = "fp16"
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        sd15_inpaint_dir, **from_pretrained_kwargs
    )
    # Issue #6101 confirms EulerAncestralDiscrete (or DDIM) reproduces
    # A1111's recolor behaviour; UniPC over-smooths the inpaint output.
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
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
        guidance_scale=float(guidance_scale),
        num_inference_steps=int(num_inference_steps),
        controlnet_conditioning_scale=float(controlnet_conditioning_scale),
        # ``strength=0.999`` mirrors A1111's "Original Latent" inpaint
        # mode: latents are seeded from image+noise instead of pure
        # noise, which keeps the lip silhouette and lets the prompt
        # actually re-color the masked region.
        strength=float(strength),
        generator=gen,
    ).images[0]
    arr = np.asarray(result.convert("RGB"), dtype=np.uint8)
    mode = "sd15_controlnet_inpaint"
    return arr, mode
