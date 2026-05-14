"""FLUX.1 Kontext anchor-view backend.

Runs the rendered face image through FLUX.1 Kontext as an in-context
image editor: source RGB is fed as the conditioning image, the edit
instruction goes in the text prompt, and the returned image is treated
as the edited anchor view by :mod:`._anchor_view_runner`.

FLUX uses flow matching, not a diffusion noise schedule, so the
``num_inference_steps`` / ``guidance_scale`` ranges differ from the
SD-family backends; defaults are taken from the Black Forest Labs
release docs.

Numerical-stability note: FLUX's T5 text encoder is known to overflow
in fp16. :func:`_resolve_flux_dtype` pins this backend to bf16 (or fp32
if explicitly requested via ``FACEGS_FLUX_DTYPE``); requests for fp16
are silently upgraded to bf16. See :func:`_validate_flux_output` for
the post-hoc black-image guard that catches the overflow when it does
slip through.

References (see ``THIRD_PARTY_NOTICES.md``):
- FLUX.1 Kontext (Black Forest Labs, 2025) - model and protocol.
"""
from __future__ import annotations

import os
from functools import lru_cache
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


FLUX_KONTEXT_NATIVE_RES = 1024
FLUX_KONTEXT_DEFAULT_GUIDANCE = 2.5
FLUX_KONTEXT_DEFAULT_STEPS = 28


def _default_flux_kontext_dir() -> Optional[str]:
    return existing_model_dir(
        "FLUX.1-Kontext-dev",
        env_var="FACEGS_FLUX_KONTEXT_LOCAL_DIR",
    )


def _patch_diffusers_attention_for_torch24() -> None:
    """Keep the working in-process FLUX path compatible with torch 2.4.

    Newer diffusers advertises ``enable_gqa`` to PyTorch SDPA. Torch 2.4
    does not accept that keyword, so remove it from diffusers' native
    attention backend registry when needed. This is not a backend fallback;
    it preserves the same FLUX Kontext pipeline path.
    """
    try:
        import torch
        from packaging.version import Version

        if Version(torch.__version__.split("+", 1)[0]) >= Version("2.5.0"):
            return
        import diffusers.models.attention_dispatch as attention_dispatch

        registry = attention_dispatch._AttentionBackendRegistry
        native = attention_dispatch.AttentionBackendName.NATIVE
        supported = registry._supported_arg_names.get(native)
        if supported is not None and "enable_gqa" in supported:
            registry._supported_arg_names[native] = tuple(
                arg for arg in supported if arg != "enable_gqa"
            )
    except Exception:
        return


_FLUX_SAFE_DTYPES = {"bfloat16", "float32"}


def _resolve_flux_dtype(requested: str) -> str:
    """Pin FLUX to a numerically stable dtype.

    FLUX.1 Kontext uses a T5-XXL text encoder whose hidden states regularly
    exceed fp16's max representable magnitude (~65504), which produces NaN
    activations and an all-zero uint8 image. bf16 has the wider exponent
    range FLUX needs; fp32 also works. This is independent of the generic
    ``FACEGS_DTYPE`` knob the rest of the pipeline uses for fp16-friendly
    SD/SDXL/IP2P backends.

    Resolution order:
      1. ``FACEGS_FLUX_DTYPE`` env override (must be in ``_FLUX_SAFE_DTYPES``).
      2. ``requested`` if already safe.
      3. Default ``bfloat16``.
    """
    override = os.environ.get("FACEGS_FLUX_DTYPE", "").strip().lower()
    if override:
        if override not in _FLUX_SAFE_DTYPES:
            raise ValueError(
                f"FACEGS_FLUX_DTYPE={override!r} is not safe for FLUX; "
                f"use one of {sorted(_FLUX_SAFE_DTYPES)}."
            )
        return override
    requested_norm = str(requested).strip().lower()
    if requested_norm in _FLUX_SAFE_DTYPES:
        return requested_norm
    return "bfloat16"


@lru_cache(maxsize=1)
def _load_flux_kontext_pipe(*, model_dir: str, device: str, dtype: str):
    import torch
    from diffusers import FluxKontextPipeline

    _patch_diffusers_attention_for_torch24()
    safe_dtype = _resolve_flux_dtype(dtype)
    if safe_dtype != str(dtype).strip().lower():
        print(
            f"[flux_kontext] requested dtype={dtype!r} is not numerically "
            f"safe for FLUX; using {safe_dtype!r} instead."
        )
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[safe_dtype]
    pipe = FluxKontextPipeline.from_pretrained(
        model_dir,
        torch_dtype=torch_dtype,
        local_files_only=True,
    )
    pipe.to(device)
    return pipe


def clear_flux_kontext_cache() -> None:
    """Release the cached FLUX pipeline before 3D optimization."""
    _load_flux_kontext_pipe.cache_clear()
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _run_flux_kontext(
    image_rgb: np.ndarray,
    prompt: str,
    *,
    seed: int,
    model_dir: str,
    device: str,
    dtype: str,
) -> np.ndarray:
    guidance = float(os.environ.get("FACEGS_FLUX_KONTEXT_GUIDANCE", str(FLUX_KONTEXT_DEFAULT_GUIDANCE)))
    steps = int(os.environ.get("FACEGS_FLUX_KONTEXT_STEPS", str(FLUX_KONTEXT_DEFAULT_STEPS)))
    import torch

    pipe = _load_flux_kontext_pipe(model_dir=model_dir, device=device, dtype=dtype)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    out = pipe(
        prompt=prompt,
        image=Image.fromarray(image_rgb),
        guidance_scale=guidance,
        num_inference_steps=steps,
        generator=gen,
    ).images[0]
    edited = np.asarray(out.convert("RGB"), dtype=np.uint8)
    _validate_flux_output(image_rgb, edited)
    return edited


def _validate_flux_output(source_rgb: np.ndarray, edited_rgb: np.ndarray) -> None:
    """Fail fast when FLUX returns a degenerate black/blank image.

    The downstream UV writeback faithfully projects whatever FLUX returns,
    so a NaN-collapsed all-black output is silently destructive. Valid
    clown edits can be dark in eye regions, so the threshold compares the
    edited mean luminance against the source's.
    """
    if edited_rgb.shape[:2] != source_rgb.shape[:2]:
        raise RuntimeError(
            f"FLUX output shape {edited_rgb.shape[:2]} does not match input "
            f"{source_rgb.shape[:2]}."
        )
    luminance = (
        0.299 * edited_rgb[..., 0].astype(np.float32)
        + 0.587 * edited_rgb[..., 1].astype(np.float32)
        + 0.114 * edited_rgb[..., 2].astype(np.float32)
    )
    source_luminance = (
        0.299 * source_rgb[..., 0].astype(np.float32)
        + 0.587 * source_rgb[..., 1].astype(np.float32)
        + 0.114 * source_rgb[..., 2].astype(np.float32)
    )
    nonblack_fraction = float(np.mean(luminance > 8.0))
    mean_luminance = float(np.mean(luminance))
    source_mean = float(np.mean(source_luminance))
    if nonblack_fraction < 0.20 or mean_luminance < max(12.0, 0.18 * source_mean):
        raise RuntimeError(
            "FLUX returned a degenerate dark image "
            f"(mean_luminance={mean_luminance:.2f}, "
            f"source_mean={source_mean:.2f}, "
            f"nonblack_fraction={nonblack_fraction:.3f})."
        )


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
    model_dir = _default_flux_kontext_dir()
    if model_dir is None:
        raise FileNotFoundError(
            "FLUX.1 Kontext model dir not found. Set FACEGS_FLUX_KONTEXT_LOCAL_DIR "
            "or run scripts/download_facegs_edit_models.py."
        )
    pos, _ = amplify(prompt, region=region, mode="ip2p", enable=prompt_amplify)
    return (
        _run_flux_kontext(
            image_rgb,
            pos,
            seed=int(seed),
            model_dir=model_dir,
            device=device,
            dtype=dtype,
        ),
        "flux_kontext",
    )


def anchor_view_flux_kontext(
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
        native_res=FLUX_KONTEXT_NATIVE_RES,
        backend_name="anchor_view_flux_kontext",
        editor_mode_label=EDITOR_MODE_IMG2IMG,
        editor_extra={
            "region": spec.region_name,
            "prompt_amplify": bool(spec.prompt_amplify),
            "preserve_detail": True,
            "flux_guidance": float(os.environ.get("FACEGS_FLUX_KONTEXT_GUIDANCE", str(FLUX_KONTEXT_DEFAULT_GUIDANCE))),
            "flux_steps": int(os.environ.get("FACEGS_FLUX_KONTEXT_STEPS", str(FLUX_KONTEXT_DEFAULT_STEPS))),
        },
    )


_register("anchor_view_flux_kontext", anchor_view_flux_kontext)
