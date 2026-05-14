"""Phase C diagnostic baseline: InstructPix2Pix on the canonical anchor view.

Compared to ``anchor_view_diffusion`` (the production SDXL backend) this
strips back to the simplest possible diffusion path:

  * One anchor view (``n_anchors=1`` is enforced regardless of spec).
  * **ROI-crop** the rendered view around the projected canonical mask
    with the same padding and helpers the SDXL backend uses, then
    resize the crop to 512x512 (IP2P's training resolution). Resizing
    the *whole* 3208x2200 frame to 512 is what the IP2P README warns
    against in Tip 6 ("the face becomes too small for the model to
    edit").
  * One pass of vanilla InstructPix2Pix.
  * No IP-Adapter, no ControlNet, no inpaint mask (IP2P does not take
    a mask).
  * Resize the edited crop back, paste into a copy of the rendered
    full frame, compute view delta = edited - rendered, mask by the
    projected region.
  * Back-project the delta to the canonical UV via barycentric splatting.
  * Hard-gate by the canonical region mask only.

Settings follow the InstructPix2Pix README: 100 inference steps,
text guidance 7.5, image guidance 1.5. The negative prompt is empty
(IP2P was trained without one).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

from src.editing.backends._prompt_templates import amplify
from src.editing.backends._roi_utils import (
    bbox_of_mask,
    resize_uint8,
)
from src.editing.backends.editor_backends import BackendResult, _register
from src.editing.backends.model_paths import existing_model_dir
from src.editing.edit_spec import EditSpec
from src.editing.runtime.anchor_view_selector import select_anchor_views
from src.editing.runtime.mask_stack import resolve_canonical_mask
from src.editing.runtime.view_to_uv import (
    project_canonical_mask_to_view,
    project_view_delta_to_uv,
)
from src.face.edit_runner_utils import render_rgb_uint8
from src.ns.camera_utils import get_dataset_cameras


ROI_PADDING_PIXELS = 64
IP2P_NATIVE_RES = 512


def _default_ip2p_dir() -> Optional[str]:
    return existing_model_dir("instruct-pix2pix", env_var="FACEGS_IP2P_LOCAL_DIR")


@lru_cache(maxsize=2)
def _load_ip2p_pipe(*, model_dir: str, device: str, dtype: str):
    import torch
    from diffusers import (
        EulerAncestralDiscreteScheduler,
        StableDiffusionInstructPix2PixPipeline,
    )

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(dtype, torch.float16)

    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        model_dir,
        torch_dtype=torch_dtype,
        safety_checker=None,
        local_files_only=True,
    )
    # IP2P README explicitly recommends Euler-Ancestral. Default scheduler in
    # diffusers is PNDM and produces visibly worse edits.
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)
    return pipe


def _run_ip2p(
    image_rgb_512: np.ndarray,
    prompt: str,
    *,
    seed: int,
    model_dir: str,
    device: str,
    dtype: str,
    num_inference_steps: int,
    guidance_scale: float,
    image_guidance_scale: float,
) -> np.ndarray:
    """Run a single 512x512 InstructPix2Pix forward pass.

    Caller is responsible for passing a 512x512 uint8 RGB crop. The
    return is a 512x512 uint8 RGB array.
    """
    if image_rgb_512.shape[:2] != (IP2P_NATIVE_RES, IP2P_NATIVE_RES):
        raise ValueError(
            f"_run_ip2p expects {IP2P_NATIVE_RES}x{IP2P_NATIVE_RES} input; "
            f"got {image_rgb_512.shape[:2]}."
        )
    import torch

    pipe = _load_ip2p_pipe(model_dir=model_dir, device=device, dtype=dtype)
    gen = torch.Generator(device=device).manual_seed(int(seed))

    out = pipe(
        prompt=prompt,
        image=Image.fromarray(image_rgb_512),
        num_inference_steps=int(num_inference_steps),
        guidance_scale=float(guidance_scale),
        image_guidance_scale=float(image_guidance_scale),
        generator=gen,
    ).images[0]
    return np.asarray(out.convert("RGB"), dtype=np.uint8)


def ip2p_single_view(
    spec: EditSpec,
    canonical: Dict[str, Any],
    pipeline: Any,
) -> BackendResult:
    region = spec.region_name
    canonical_target_mask, mask_diag = resolve_canonical_mask(
        spec=spec,
        canonical=canonical,
        anchor_rgb=None,
        anchor_camera=None,
    )
    canonical_target_mask = canonical_target_mask.astype(bool)
    proxy = canonical["surface_proxy"]
    if proxy is None:
        raise RuntimeError("ip2p_single_view requires canonical['surface_proxy'].")

    camera_entries = get_dataset_cameras(pipeline)
    # IP2P historically clamped n_anchors=1 because the diagnostic baseline
    # is single-view by definition. The comprehensive editing upgrade
    # (Phase 2A) relaxes that floor: we still consume only the first
    # anchor here (because IP2P is a single-pass diagnostic), but the
    # spec's n_anchors is left intact in diagnostics so multi-anchor
    # backends can reuse the same spec without modification.
    anchors = select_anchor_views(
        canonical=canonical,
        camera_entries=camera_entries,
        n_anchors=max(1, int(spec.n_anchors)),
    )
    anchor = anchors[0]

    rendered = render_rgb_uint8(pipeline, anchor.camera)
    view_h, view_w = rendered.shape[:2]

    view_target_mask = project_canonical_mask_to_view(
        camera=anchor.camera,
        proxy=proxy,
        canonical_mask=canonical_target_mask.astype(np.float32),
        view_shape=(view_h, view_w),
    )
    visible = view_target_mask > 0.5
    if not np.any(visible):
        raise RuntimeError(
            f"Region {region!r} is not visible from the canonical anchor view "
            f"(image_idx={anchor.image_idx}). IP2P baseline requires a visible region."
        )

    model_dir = _default_ip2p_dir()
    if model_dir is None:
        raise FileNotFoundError(
            "InstructPix2Pix model dir not found. Set FACEGS_IP2P_LOCAL_DIR."
        )

    # ROI crop (matches the SDXL anchor backend recipe verbatim).
    x0, y0, x1, y1 = bbox_of_mask(view_target_mask, ROI_PADDING_PIXELS, (view_h, view_w))
    crop_view = rendered[y0:y1, x0:x1]
    crop_view_512 = resize_uint8(
        crop_view, (IP2P_NATIVE_RES, IP2P_NATIVE_RES), mode="lanczos"
    )

    num_steps = int(os.environ.get("FACEGS_IP2P_STEPS", "100"))
    text_cfg = float(os.environ.get("FACEGS_IP2P_GUIDANCE", "7.5"))
    image_cfg = float(os.environ.get("FACEGS_IP2P_IMAGE_GUIDANCE", "1.5"))

    # IP2P is instruction-tuned -- declarative prompts under-fire the
    # model. Rewrite to imperative form via the ip2p prompt template
    # registry. The negative suffix is dropped here because IP2P was
    # trained without negative prompts (README: "no negative prompt").
    amplified_prompt, _neg_unused = amplify(
        spec.prompt,
        region=region,
        mode="ip2p",
        enable=bool(spec.prompt_amplify),
    )

    edited_512 = _run_ip2p(
        crop_view_512,
        amplified_prompt,
        seed=spec.seed,
        model_dir=model_dir,
        device=os.environ.get("FACEGS_DEVICE", "cuda"),
        dtype=os.environ.get("FACEGS_DTYPE", "float16"),
        num_inference_steps=num_steps,
        guidance_scale=text_cfg,
        image_guidance_scale=image_cfg,
    )

    # Resize the edited crop back to the original ROI size and paste
    # into a copy of the rendered full frame.
    crop_h = y1 - y0
    crop_w = x1 - x0
    edited_crop = resize_uint8(edited_512, (crop_w, crop_h), mode="lanczos")
    edited_full = rendered.copy()
    edited_full[y0:y1, x0:x1] = edited_crop

    view_delta = edited_full.astype(np.float32) - rendered.astype(np.float32)
    view_delta[~visible] = 0.0

    uv_height, uv_width = canonical_target_mask.shape
    uv_delta, uv_coverage = project_view_delta_to_uv(
        camera=anchor.camera,
        proxy=proxy,
        view_delta_rgb=view_delta,
        view_mask=visible.astype(np.float32),
        uv_size=(uv_height, uv_width),
    )

    keep = canonical_target_mask & uv_coverage
    final_uv_delta = np.zeros_like(uv_delta)
    final_uv_delta[keep] = uv_delta[keep]

    diagnostics = {
        "backend": "ip2p_single_view",
        "mask_stack": mask_diag,
        "region": region,
        "anchor_image_idx": int(anchor.image_idx),
        "view_shape": [int(view_h), int(view_w)],
        "view_visible_pixels": int(visible.sum()),
        "roi_xyxy": [int(x0), int(y0), int(x1), int(y1)],
        "view_delta_max_abs": float(np.max(np.abs(view_delta))),
        "uv_coverage_pixels": int(uv_coverage.sum()),
        "uv_kept_pixels": int(keep.sum()),
        "uv_target_pixels": int(canonical_target_mask.sum()),
        "uv_kept_fraction": (
            float(keep.sum()) / max(1.0, float(canonical_target_mask.sum()))
        ),
        "uv_delta_max_abs": float(np.max(np.abs(final_uv_delta))),
        "ip2p_num_inference_steps": int(num_steps),
        "ip2p_guidance_scale": float(text_cfg),
        "ip2p_image_guidance_scale": float(image_cfg),
        "ip2p_prompt_amplified": bool(spec.prompt_amplify),
        "ip2p_prompt_used": amplified_prompt,
    }
    return BackendResult(
        uv_delta_rgb=final_uv_delta,
        canonical_target_mask=canonical_target_mask,
        owner_mask=None,
        diagnostics=diagnostics,
    )


_register("ip2p_single_view", ip2p_single_view)
