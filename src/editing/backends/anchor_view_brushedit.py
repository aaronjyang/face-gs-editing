"""Experimental BrushEdit/BrushNet-style masked inpainting backend."""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

from src.editing.backends.model_paths import model_root
from src.editing.backends._anchor_view_runner import (
    EDITOR_MODE_INPAINT,
    run_anchor_view_pipeline,
)
from src.editing.backends._prompt_templates import amplify
from src.editing.backends.editor_backends import _register
from src.editing.edit_spec import EditSpec


BRUSHEDIT_NATIVE_RES = 1024
DEFAULT_BRUSHEDIT_BASE = "realisticVisionV60B1_v51VAE"
_STOCK_DIFFUSERS_MODULES: Optional[Dict[str, object]] = None
_STOCK_SYS_PATH: Optional[Tuple[str, ...]] = None


def _default_brushedit_dir() -> Optional[str]:
    env = os.environ.get("FACEGS_BRUSHEDIT_LOCAL_DIR")
    if env and Path(env).is_dir():
        return env
    root = model_root()
    for candidate in (
        root / "BrushEdit",
        root.parent / "brushnet",
    ):
        if candidate.is_dir():
            return str(candidate)
    return None


def _default_brushedit_code_dir() -> Optional[str]:
    env = os.environ.get("FACEGS_BRUSHEDIT_CODE_DIR")
    if env and Path(env).is_dir():
        return env
    scratch = Path(os.environ.get("FACEGS_SCRATCH_ROOT", str(model_root().parents[1])))
    candidate = scratch / "third_party" / "BrushEdit" / "src"
    if candidate.is_dir():
        return str(candidate)
    return None


def _default_brushnet_dir(model_dir: str) -> str:
    env = os.environ.get("FACEGS_BRUSHNET_LOCAL_DIR")
    if env:
        return env
    return str(Path(model_dir) / "brushnetX")


def _default_brushedit_base_dir(model_dir: str) -> str:
    env = os.environ.get("FACEGS_BRUSHEDIT_BASE_MODEL_DIR")
    if env:
        return env
    base_name = os.environ.get("FACEGS_BRUSHEDIT_BASE_MODEL", DEFAULT_BRUSHEDIT_BASE)
    return str(Path(model_dir) / "base_model" / base_name)


def _import_brushnet_classes():
    """Import BrushNet from the upstream BrushEdit diffusers fork.

    The released BrushNet classes are not in the stock diffusers package in
    this environment. BrushEdit vendors a diffusers fork under ``src/``; use it
    only inside this backend so the rest of FaceGS can keep using the installed
    diffusers package.
    """
    code_dir = _default_brushedit_code_dir()
    if code_dir is None:
        raise FileNotFoundError(
            "BrushEdit code dir not found. Clone TencentARC/BrushEdit to "
            "$FACEGS_SCRATCH_ROOT/third_party/BrushEdit or set "
            "FACEGS_BRUSHEDIT_CODE_DIR to its src directory."
        )

    # BrushEdit's vendored diffusers expects an older huggingface_hub symbol.
    import huggingface_hub  # noqa: PLC0415

    if not hasattr(huggingface_hub, "cached_download"):
        huggingface_hub.cached_download = huggingface_hub.hf_hub_download

    global _STOCK_DIFFUSERS_MODULES, _STOCK_SYS_PATH
    if _STOCK_DIFFUSERS_MODULES is None:
        _STOCK_DIFFUSERS_MODULES = {
            name: module
            for name, module in sys.modules.items()
            if name == "diffusers" or name.startswith("diffusers.")
        }
        _STOCK_SYS_PATH = tuple(sys.path)

    existing = sys.modules.get("diffusers")
    if existing is not None and not hasattr(existing, "StableDiffusionBrushNetPipeline"):
        for name in list(sys.modules):
            if name == "diffusers" or name.startswith("diffusers."):
                del sys.modules[name]
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)

    from diffusers import (  # noqa: PLC0415
        BrushNetModel,
        StableDiffusionBrushNetPipeline,
        UniPCMultistepScheduler,
    )

    return BrushNetModel, StableDiffusionBrushNetPipeline, UniPCMultistepScheduler


def _restore_stock_diffusers_modules() -> None:
    """Undo BrushEdit's vendored diffusers import side effects.

    BrushEdit must use its own diffusers fork for BrushNet classes, but leaving
    that fork in ``sys.modules`` breaks the stock diffusers backends used by
    IP2P/SDXL/FLUX. Cached BrushEdit pipeline objects keep their class
    references, so restoring the module table after each call is safe and keeps
    the rest of the process healthy.
    """
    if _STOCK_DIFFUSERS_MODULES is None:
        return
    for name in list(sys.modules):
        if name == "diffusers" or name.startswith("diffusers."):
            del sys.modules[name]
    sys.modules.update(_STOCK_DIFFUSERS_MODULES)
    if _STOCK_SYS_PATH is not None:
        code_dir = _default_brushedit_code_dir()
        if code_dir:
            sys.path[:] = [p for p in sys.path if p != code_dir]


@lru_cache(maxsize=2)
def _load_brushedit_pipe(
    *,
    model_dir: str,
    brushnet_dir: str,
    base_model_dir: str,
    device: str,
    dtype: str,
):
    import torch  # noqa: PLC0415

    BrushNetModel, StableDiffusionBrushNetPipeline, UniPCMultistepScheduler = (
        _import_brushnet_classes()
    )
    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(dtype, torch.float16)

    if not Path(brushnet_dir).is_dir():
        raise FileNotFoundError(f"BrushNet checkpoint dir not found: {brushnet_dir}")
    if not Path(base_model_dir).is_dir():
        raise FileNotFoundError(f"BrushEdit base model dir not found: {base_model_dir}")

    brushnet = BrushNetModel.from_pretrained(
        brushnet_dir,
        torch_dtype=torch_dtype,
        local_files_only=True,
    )
    pipe = StableDiffusionBrushNetPipeline.from_pretrained(
        base_model_dir,
        brushnet=brushnet,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=False,
        local_files_only=True,
        safety_checker=None,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    if os.environ.get("FACEGS_BRUSHEDIT_CPU_OFFLOAD", "0").lower() in {"1", "true", "yes", "on"}:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe


def _run_brushedit_inpaint(
    image_rgb: np.ndarray,
    mask01: np.ndarray,
    prompt: str,
    *,
    seed: int,
    model_dir: str,
    device: str,
    dtype: str,
) -> np.ndarray:
    import torch

    brushnet_dir = _default_brushnet_dir(model_dir)
    base_model_dir = _default_brushedit_base_dir(model_dir)
    try:
        pipe = _load_brushedit_pipe(
            model_dir=model_dir,
            brushnet_dir=brushnet_dir,
            base_model_dir=base_model_dir,
            device=device,
            dtype=dtype,
        )
        gen_device = device if str(device).startswith("cuda") else "cpu"
        gen = torch.Generator(device=gen_device).manual_seed(int(seed))
        mask = (mask01 > 0.5).astype(np.float32)[..., None]
        masked_image = image_rgb.astype(np.float32) * (1.0 - mask)
        init_img = Image.fromarray(masked_image.astype(np.uint8), mode="RGB")
        mask_img = Image.fromarray(
            (mask.astype(np.uint8).repeat(3, axis=-1) * 255),
            mode="RGB",
        )
        negative_prompt = os.environ.get(
            "FACEGS_BRUSHEDIT_NEGATIVE_PROMPT",
            "hair changes, hoodie changes, background changes, face shape changes, "
            "identity change, blurry, low quality, waxy skin, plastic skin",
        )
        out = pipe(
            prompt,
            init_img,
            mask_img,
            negative_prompt=negative_prompt,
            brushnet_conditioning_scale=float(
                os.environ.get("FACEGS_BRUSHEDIT_CONDITIONING_SCALE", "1.0")
            ),
            guidance_scale=float(os.environ.get("FACEGS_BRUSHEDIT_GUIDANCE", "10.0")),
            num_inference_steps=int(os.environ.get("FACEGS_BRUSHEDIT_STEPS", "45")),
            generator=gen,
        ).images[0]
        if os.environ.get("FACEGS_BRUSHEDIT_BLEND", "0").lower() in {"1", "true", "yes", "on"}:
            import cv2  # noqa: PLC0415

            edited = np.asarray(out.convert("RGB"), dtype=np.float32)
            blur = cv2.GaussianBlur(mask * 255.0, (21, 21), 0) / 255.0
            blur = blur[..., None] if blur.ndim == 2 else blur
            pasted = image_rgb.astype(np.float32) * (1.0 - blur) + edited * blur
            return np.clip(pasted, 0.0, 255.0).astype(np.uint8)
        return np.asarray(out.convert("RGB"), dtype=np.uint8)
    finally:
        _restore_stock_diffusers_modules()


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
    model_dir = _default_brushedit_dir()
    if model_dir is None:
        raise FileNotFoundError(
            "BrushEdit/BrushNet model dir not found. Set FACEGS_BRUSHEDIT_LOCAL_DIR "
            "or run scripts/download_facegs_edit_models.py."
        )
    pos, neg = amplify(prompt, region=region, mode="inpaint", enable=prompt_amplify)
    if neg:
        pos = f"{pos}. Avoid: {neg}"
    return (
        _run_brushedit_inpaint(
            image_rgb,
            mask01,
            pos,
            seed=int(seed),
            model_dir=model_dir,
            device=device,
            dtype=dtype,
        ),
        "brushedit_inpaint",
    )


def anchor_view_brushedit(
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
        native_res=BRUSHEDIT_NATIVE_RES,
        backend_name="anchor_view_brushedit",
        editor_mode_label=EDITOR_MODE_INPAINT,
        editor_extra={
            "region": spec.region_name,
            "prompt_amplify": bool(spec.prompt_amplify),
            "preserve_detail": True,
        },
    )


_register("anchor_view_brushedit", anchor_view_brushedit)
