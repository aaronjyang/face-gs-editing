"""Shared anchor-view runner for the img2img backend family.

Every img2img backend boils down to:

  1. Resolve the final canonical mask via the multi-source stack.
  2. Pick anchors with target-aware selection (or the override list).
  3. For each anchor:
     a. Render the anchor (with optional ``render_only_target`` trick).
     b. Project the canonical mask to view space; crop the ROI.
     c. Resize crop / mask / control image to native diffusion resolution.
     d. Call the supplied editor function.
     e. Resize the edited crop back, paste into a copy of the rendered
        full frame.
     f. Compute view delta and back-project it to UV.
  4. Aggregate per-anchor UV deltas under one of four ownership modes
     (``best_owner``, ``primary_plus_fill``, ``mean``, ``median``).

The shared runner here centralises (1)-(4) so each backend only supplies
``editor_fn`` (a closure that runs its specific diffusion helper) and a
``control_provider`` (a closure that turns a rendered crop into the
ControlNet conditioning image, or returns ``None`` for the no-ControlNet
case).

This module deliberately does **not** modify the existing inpaint
backends; they predate the runner and are left in place for backwards
compatibility. New backends should use this runner.

Relation to prior work
----------------------
The "render -> 2D edit -> back-project -> repeat" structure is shared with
Instruct-NeRF2NeRF (Haque et al., ICCV 2023; arXiv:2303.12789) and
GaussianEditor (Chen et al., CVPR 2024; arXiv:2311.14521). The FaceGS-specific
choice is *what* gets back-projected and *how* multi-view edits are reconciled:
FaceGS deposits per-pixel deltas into the FLAME canonical UV (see
:mod:`src.editing.runtime.view_to_uv`) and assigns one owner anchor per texel
(``best_owner`` / ``primary_plus_fill``), which limits the soft, view-averaged
appearance that comes from blending inconsistent RGB edits across anchors.
``mean`` and ``median`` aggregate per-texel across anchors (owner sentinel
``-3``) and are provided as baselines for the ownership ablation.

Canonical references (licenses and vendored bits: ``THIRD_PARTY_NOTICES.md``):
- Instruct-NeRF2NeRF: Haque et al., *Editing 3D Scenes with Instructions*,
  ICCV 2023. https://arxiv.org/abs/2303.12789
- GaussianEditor: Chen et al., *Swift and Controllable 3D Editing with
  Gaussian Splatting*, CVPR 2024. https://arxiv.org/abs/2311.14521

(These are conceptual comparisons; FaceGS uses its own FLAME/VHAP UV
deposition and Nerfstudio splatfacto training, not GaussianEditor's code path.)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.editing.backends._geometry_conditioning import render_rgb_depth_alpha
from src.editing.backends._roi_utils import (
    bbox_of_mask,
    resize_mask01,
    resize_uint8,
)
from src.editing.backends._target_only_render import (
    compose_delta as _compose_target_only_delta,
    render_full_and_target_only,
    select_target_gaussian_ids,
)
from src.editing.edit_spec import EditSpec
from src.editing.runtime.view_to_uv import (
    project_canonical_mask_to_view,
    project_view_delta_to_uv,
)
from src.face.edit_runner_utils import render_rgb_uint8
from src.face.projection import camera_intrinsics_matrix
from src.ns.camera_utils import get_dataset_cameras


ROI_PADDING_PIXELS = 64

# Supported ``mode`` strings for editor closures. Used by the prompt
# amplifier to pick the right suffix.
EDITOR_MODE_IMG2IMG = "img2img"
EDITOR_MODE_INPAINT = "inpaint"


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _filtered_view_delta(
    *,
    rendered_full: np.ndarray,
    edited_full: np.ndarray,
    visible: np.ndarray,
    preserve_detail: bool,
    complete_full_face_base: bool = False,
) -> np.ndarray:
    """Return an edit delta, optionally preserving source high frequencies.

    Broad face-paint edits should carry low-frequency color/material changes
    without replacing pores and Gaussian texture everywhere. Strong accent
    pixels still use the raw delta so red noses, lips, and eye makeup stay
    crisp.
    """
    raw = edited_full.astype(np.float32) - rendered_full.astype(np.float32)
    raw[~visible] = 0.0
    if complete_full_face_base:
        raw = _complete_full_face_base_delta(
            rendered_full=rendered_full,
            edited_full=edited_full,
            visible=visible,
            view_delta=raw,
        )

    if not preserve_detail or not np.any(visible):
        return raw

    try:
        import cv2  # noqa: PLC0415

        src = rendered_full.astype(np.float32)
        edt = edited_full.astype(np.float32)
        src_low = cv2.GaussianBlur(src, (0, 0), sigmaX=3.0, sigmaY=3.0)
        edt_low = cv2.GaussianBlur(edt, (0, 0), sigmaX=3.0, sigmaY=3.0)
        low_delta = edt_low - src_low
        mag = np.mean(np.abs(raw), axis=-1)
        accent = visible & (mag >= float(os.environ.get("FACEGS_DETAIL_ACCENT_DELTA", "42.0")))
        out = low_delta
        out[accent] = raw[accent]
        out[~visible] = 0.0
        return out.astype(np.float32)
    except Exception:
        return raw


def _prompt_wants_full_face_base(prompt: str, region_name: str) -> bool:
    if str(region_name).strip().lower() not in {"face", "full_face", "skin", "face_inclusive"}:
        return False
    text = str(prompt).lower()
    return any(
        phrase in text
        for phrase in (
            "clown",
            "white face paint",
            "face paint",
            "makeup",
            "painted face",
        )
    )


def _parse_rgb_env(name: str, default: Tuple[int, int, int]) -> np.ndarray:
    raw = os.environ.get(name)
    if raw:
        try:
            vals = [int(v.strip()) for v in raw.split(",")]
            if len(vals) == 3:
                return np.asarray([np.clip(v, 0, 255) for v in vals], dtype=np.float32)
        except Exception:
            pass
    return np.asarray(default, dtype=np.float32)


def _complete_full_face_base_delta(
    *,
    rendered_full: np.ndarray,
    edited_full: np.ndarray,
    visible: np.ndarray,
    view_delta: np.ndarray,
) -> np.ndarray:
    """Fill full-face makeup holes where the editor left skin unchanged.

    IP2P often makes a convincing clown face but leaves forehead or cheek
    islands as original skin. For the full-face makeup acceptance case, those
    are not intentional "preserve detail" pixels; they are under-edits. This
    pass only touches visible pixels whose raw editor delta is tiny and whose
    source luminance looks like face surface, then shifts the low-frequency
    color toward an off-white base while retaining source high-frequency detail.
    Strong red/blue/black accents from the editor keep the original raw delta.
    """
    if not np.any(visible):
        return view_delta
    try:
        import cv2  # noqa: PLC0415

        threshold = float(os.environ.get("FACEGS_FULL_FACE_BASE_UNDEREDIT_DELTA", "30.0"))
        alpha = float(os.environ.get("FACEGS_FULL_FACE_BASE_ALPHA", "0.92"))
        target = _parse_rgb_env("FACEGS_FULL_FACE_BASE_RGB", (238, 235, 228))

        raw = edited_full.astype(np.float32) - rendered_full.astype(np.float32)
        raw_mag = np.mean(np.abs(raw), axis=-1)
        src = rendered_full.astype(np.float32)
        src_low = cv2.GaussianBlur(src, (0, 0), sigmaX=5.0, sigmaY=5.0)
        luma = 0.299 * src[..., 0] + 0.587 * src[..., 1] + 0.114 * src[..., 2]

        # Avoid forcing white into dark brows, nostril/mouth shadows, and
        # specular eye highlights if parser exclusions are unavailable.
        editable_luma = (luma >= 62.0) & (luma <= 235.0)
        underpaint = visible & editable_luma & (raw_mag < threshold)
        if not np.any(underpaint):
            return view_delta

        k = int(os.environ.get("FACEGS_FULL_FACE_BASE_CLOSE_PX", "3"))
        if k > 0:
            kernel = np.ones((2 * k + 1, 2 * k + 1), dtype=np.uint8)
            underpaint = (
                cv2.morphologyEx(underpaint.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
                > 0
            ) & visible & editable_luma & (raw_mag < threshold)

        repaired = view_delta.copy()
        base_delta = (target[None, None, :] - src_low) * alpha
        repaired[underpaint] = base_delta[underpaint]
        repaired[~visible] = 0.0
        return repaired.astype(np.float32)
    except Exception:
        return view_delta


def _complete_full_face_uv_delta(
    *,
    canvas_rgb: np.ndarray,
    uv_delta_rgb: np.ndarray,
    final_mask: np.ndarray,
    owner_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Fill remaining full-face UV holes with a conservative paint base."""
    missing = (final_mask > 0) & (owner_mask < 0)
    meta: Dict[str, Any] = {"enabled": False, "filled_pixels": 0}
    if not np.any(missing):
        return uv_delta_rgb, owner_mask, meta
    try:
        import cv2  # noqa: PLC0415

        target = _parse_rgb_env("FACEGS_FULL_FACE_BASE_RGB", (238, 235, 228))
        alpha = float(os.environ.get("FACEGS_FULL_FACE_BASE_ALPHA", "0.92"))
        canvas = canvas_rgb.astype(np.float32)
        canvas_low = cv2.GaussianBlur(canvas, (0, 0), sigmaX=3.0, sigmaY=3.0)
        repaired = uv_delta_rgb.copy()
        repaired[missing] = (target[None, None, :] - canvas_low)[missing] * alpha
        repaired_owner = owner_mask.copy()
        repaired_owner[missing] = -2
        return (
            repaired.astype(np.float32),
            repaired_owner,
            {
                "enabled": True,
                "filled_pixels": int(np.count_nonzero(missing)),
                "target_rgb": [int(v) for v in target.tolist()],
                "alpha": float(alpha),
            },
        )
    except Exception as exc:  # noqa: BLE001
        return uv_delta_rgb, owner_mask, {"enabled": False, "filled_pixels": 0, "reason": str(exc)}


# ---------------------------------------------------------------------------
# Anchor selection.
# ---------------------------------------------------------------------------


def _select_anchors_for_spec(spec: EditSpec, canonical: Dict[str, Any], pipeline: Any):
    """Pick anchors using the target-aware selector (or explicit override).

    Returns a list of ``CanonicalAnchorView`` objects sorted by deposit
    priority (best-first).
    """
    from src.editing.runtime.anchor_view_selector import (  # noqa: PLC0415
        select_anchor_views,
        select_anchor_views_for_region,
    )

    camera_entries = get_dataset_cameras(pipeline)
    if spec.anchor_image_ids is not None:
        return select_anchor_views(
            canonical=canonical,
            camera_entries=camera_entries,
            n_anchors=len(spec.anchor_image_ids),
            explicit_image_ids=list(spec.anchor_image_ids),
        )
    return select_anchor_views_for_region(
        canonical=canonical,
        camera_entries=camera_entries,
        pipeline=pipeline,
        n_anchors=int(spec.n_anchors),
        region_name=spec.region_name,
    )


# ---------------------------------------------------------------------------
# Per-anchor processing.
# ---------------------------------------------------------------------------


EditorFn = Callable[..., Tuple[np.ndarray, str]]
"""Signature: ``(image_rgb_n, control_rgb_n_or_None, prompt, negative_suffix,
seed, device, dtype, **kwargs) -> (edited_n_rgb_u8, mode_label)``."""

ControlProvider = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    Optional[np.ndarray],
]
"""Signature: ``(rendered_full_rgb, depth, alpha, K, view_target_mask)
-> [H, W, 3] uint8 control image | None``."""


def _process_anchor_with_editor(
    *,
    pipeline: Any,
    camera: Any,
    proxy: Any,
    canonical_mask: np.ndarray,
    canonical_full: Dict[str, Any],
    region_name: str,
    spec: EditSpec,
    editor_fn: EditorFn,
    control_provider: Optional[ControlProvider],
    native_res: int,
    device: str,
    dtype: str,
    use_render_only_target: bool,
    padding: int = ROI_PADDING_PIXELS,
    editor_extra: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Process a single anchor view.

    Returns ``(uv_delta, uv_coverage, uv_confidence, uv_target_rgb,
    uv_target_coverage, diagnostics)``. The caller
    is responsible for best-owner deposition across anchors.
    """
    editor_extra = dict(editor_extra or {})

    # Render either with or without geometry channels depending on
    # whether the control_provider needs them.
    needs_geometry = control_provider is not None
    if needs_geometry:
        rendered_full, depth_2d, alpha_2d = render_rgb_depth_alpha(pipeline, camera)
    else:
        rendered_full = render_rgb_uint8(pipeline, camera)
        depth_2d = np.zeros(rendered_full.shape[:2], dtype=np.float32)
        alpha_2d = np.ones(rendered_full.shape[:2], dtype=np.float32)
    view_h, view_w = rendered_full.shape[:2]

    from src.editing.runtime.mask_stack import resolve_canonical_mask  # noqa: PLC0415

    # Re-resolve the mask with this anchor's rendered RGB/camera so live
    # parser, color, and landmark layers actually run.
    live_mask, live_mask_diag = resolve_canonical_mask(
        spec=spec,
        canonical=canonical_full,
        anchor_rgb=rendered_full,
        anchor_camera=camera,
    )
    if np.any(live_mask):
        canonical_mask = live_mask.astype(np.uint8)

    # Project the canonical mask to view space (this is the static canonical
    # mask plus the live per-anchor layers when available).
    view_target_mask = project_canonical_mask_to_view(
        camera=camera,
        proxy=proxy,
        canonical_mask=canonical_mask.astype(np.float32),
        view_shape=(view_h, view_w),
    )
    visible = view_target_mask > 0.5
    if not np.any(visible):
        return (
            np.zeros((canonical_mask.shape[0], canonical_mask.shape[1], 3), dtype=np.float32),
            np.zeros(canonical_mask.shape, dtype=bool),
            np.zeros(canonical_mask.shape, dtype=np.float32),
            np.zeros((canonical_mask.shape[0], canonical_mask.shape[1], 3), dtype=np.float32),
            np.zeros(canonical_mask.shape, dtype=bool),
            {"skipped": "region not visible from this anchor"},
        )

    # Optional render-only-target.
    rendered_target_only: Optional[np.ndarray] = None
    target_gaussian_ids: List[int] = []
    if use_render_only_target:
        target_gaussian_ids = select_target_gaussian_ids(
            canonical=canonical_full,
            final_canonical_mask=canonical_mask,
            region_name=region_name,
        )
        if target_gaussian_ids:
            _, rendered_target_only = render_full_and_target_only(
                pipeline=pipeline,
                camera=camera,
                target_gaussian_ids=target_gaussian_ids,
            )

    # Choose which image is the "diffusion source": target-only when
    # we have one and the spec asks for it; otherwise the full render.
    diffusion_source = (
        rendered_target_only if rendered_target_only is not None else rendered_full
    )

    # ROI crop.
    x0, y0, x1, y1 = bbox_of_mask(view_target_mask, padding, (view_h, view_w))
    crop_view = diffusion_source[y0:y1, x0:x1]
    crop_mask = view_target_mask[y0:y1, x0:x1]
    crop_view_n = resize_uint8(crop_view, (native_res, native_res), mode="lanczos")
    crop_mask_n = resize_mask01(crop_mask, (native_res, native_res))

    crop_control_n: Optional[np.ndarray] = None
    if control_provider is not None:
        K = camera_intrinsics_matrix(camera)
        full_control = control_provider(rendered_full, depth_2d, alpha_2d, K, view_target_mask)
        if full_control is not None:
            crop_control = full_control[y0:y1, x0:x1]
            crop_control_n = resize_uint8(
                crop_control, (native_res, native_res), mode="bilinear"
            )

    edited_n, mode_label = editor_fn(
        image_rgb=crop_view_n,
        control_rgb=crop_control_n,
        mask01=crop_mask_n,
        prompt=spec.prompt,
        seed=int(spec.seed),
        device=device,
        dtype=dtype,
        **editor_extra,
    )

    # Resize edited crop back, paste into a copy of the source.
    crop_h = y1 - y0
    crop_w = x1 - x0
    edited_crop = resize_uint8(edited_n, (crop_w, crop_h), mode="lanczos")
    edited_full = diffusion_source.copy()
    edited_full[y0:y1, x0:x1] = edited_crop

    preserve_detail = bool(editor_extra.get("preserve_detail", False))
    if rendered_target_only is not None:
        # When we used target-only as the diffusion source, the delta
        # is computed against target-only and then masked to the projected
        # target mask before back-projection. This is the
        # GaussianEditor render-only-target trick.
        view_delta = _compose_target_only_delta(
            view_full=rendered_full,
            view_target_only=rendered_target_only,
            edited_target_only=edited_full,
            target_mask01=visible.astype(np.float32),
        )
    else:
        complete_full_face_base = _env_flag(
            "FACEGS_FULL_FACE_BASE_COMPLETION",
            _prompt_wants_full_face_base(spec.prompt, spec.region_name),
        )
        view_delta = _filtered_view_delta(
            rendered_full=rendered_full,
            edited_full=edited_full,
            visible=visible,
            preserve_detail=preserve_detail,
            complete_full_face_base=complete_full_face_base,
        )

    uv_delta, uv_coverage = project_view_delta_to_uv(
        camera=camera,
        proxy=proxy,
        view_delta_rgb=view_delta,
        view_mask=visible.astype(np.float32),
        uv_size=canonical_mask.shape,
        splat_filter=str(getattr(spec, "reprojection_filter", "nearest")),
    )
    uv_target_rgb, uv_target_coverage = project_view_delta_to_uv(
        camera=camera,
        proxy=proxy,
        view_delta_rgb=edited_full.astype(np.float32),
        view_mask=visible.astype(np.float32),
        uv_size=canonical_mask.shape,
        splat_filter=str(getattr(spec, "reprojection_filter", "nearest")),
    )
    delta_mag = np.mean(np.abs(uv_delta), axis=-1)
    # Confidence is intentionally winner-take-all. Coverage is mandatory;
    # among covered texels, prefer anchors that actually changed the crop
    # while keeping anchor priority as the stable tie breaker.
    edit_signal = np.clip(delta_mag / 32.0, 0.0, 1.0).astype(np.float32)
    uv_confidence = uv_coverage.astype(np.float32) * (0.75 + 0.25 * edit_signal)

    diag = {
        "editor_mode_label": mode_label,
        "view_shape": [int(view_h), int(view_w)],
        "view_visible_pixels": int(visible.sum()),
        "roi_xyxy": [int(x0), int(y0), int(x1), int(y1)],
        "view_delta_max_abs": float(np.max(np.abs(view_delta))),
        "uv_coverage_pixels": int(uv_coverage.sum()),
        "render_only_target": bool(rendered_target_only is not None),
        "n_target_gaussians": int(len(target_gaussian_ids)),
        "live_mask_stack": live_mask_diag,
        "detail_preserve_delta": bool(preserve_detail),
        "full_face_base_completion": bool(
            rendered_target_only is None
            and _env_flag(
                "FACEGS_FULL_FACE_BASE_COMPLETION",
                _prompt_wants_full_face_base(spec.prompt, spec.region_name),
            )
        ),
        "reprojection_filter": str(getattr(spec, "reprojection_filter", "nearest")),
    }
    return uv_delta, uv_coverage, uv_confidence, uv_target_rgb, uv_target_coverage, diag


def _aggregate_per_anchor_deltas(
    per_anchor: List[Dict[str, np.ndarray]],
    mode: str,
    final_mask_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate per-anchor UV deltas for the ownership ablation (mean / median).

    Each entry in ``per_anchor`` must contain ``uv_delta`` (H,W,3),
    ``uv_coverage`` (H,W bool), ``uv_target_rgb`` (H,W,3), and ``score``
    (H,W float).

    **Mean** (per texel, per channel): average only over anchors whose
    ``uv_coverage`` is true there, so a texel seen in one anchor is not diluted
    by anchors that do not cover it.

    **Median** (per texel, per channel): ``numpy.nanmedian`` over covering
    anchors after masking non-covering votes with NaN; all-NaN texels become
    zero delta.

    Texels with coverage from at least one anchor get ``owner_mask == -3``
    (aggregated); texels never covered keep ``-1`` (unowned), matching the
    sentinel scheme used in :func:`run_anchor_view_pipeline` for the final
    ``keep`` gate.
    """
    uv_h, uv_w = final_mask_shape
    accumulated_delta = np.zeros((uv_h, uv_w, 3), dtype=np.float32)
    accumulated_target_rgb = np.zeros((uv_h, uv_w, 3), dtype=np.float32)
    owner_mask = np.full((uv_h, uv_w), -1, dtype=np.int32)
    owner_confidence = np.zeros((uv_h, uv_w), dtype=np.float32)
    if not per_anchor:
        return accumulated_delta, accumulated_target_rgb, owner_mask, owner_confidence

    deltas = np.stack([a["uv_delta"].astype(np.float32) for a in per_anchor], axis=0)
    targets = np.stack([a["uv_target_rgb"].astype(np.float32) for a in per_anchor], axis=0)
    coverage = np.stack([a["uv_coverage"].astype(bool) for a in per_anchor], axis=0)
    scores = np.stack([a["score"].astype(np.float32) for a in per_anchor], axis=0)

    cov_count = coverage.sum(axis=0).astype(np.float32)
    any_cov = cov_count > 0
    cov_f = coverage.astype(np.float32)

    if mode == "mean":
        denom = np.maximum(cov_count, 1.0)
        accumulated_delta = (deltas * cov_f[..., None]).sum(axis=0) / denom[..., None]
        accumulated_target_rgb = (targets * cov_f[..., None]).sum(axis=0) / denom[..., None]
        score_sum = (scores * cov_f).sum(axis=0)
        owner_confidence = score_sum / denom
    elif mode == "median":
        masked_deltas = np.where(coverage[..., None], deltas, np.nan)
        masked_targets = np.where(coverage[..., None], targets, np.nan)
        masked_scores = np.where(coverage, scores, np.nan)
        with np.errstate(invalid="ignore", all="ignore"):
            median_delta = np.nanmedian(masked_deltas, axis=0)
            median_target = np.nanmedian(masked_targets, axis=0)
            median_score = np.nanmedian(masked_scores, axis=0)
        median_delta = np.where(np.isnan(median_delta), 0.0, median_delta)
        median_target = np.where(np.isnan(median_target), 0.0, median_target)
        median_score = np.where(np.isnan(median_score), 0.0, median_score)
        accumulated_delta = median_delta.astype(np.float32)
        accumulated_target_rgb = median_target.astype(np.float32)
        owner_confidence = median_score.astype(np.float32)
    else:
        raise ValueError(f"Unsupported aggregation mode: {mode!r}")

    accumulated_delta[~any_cov] = 0.0
    accumulated_target_rgb[~any_cov] = 0.0
    owner_confidence[~any_cov] = 0.0
    owner_mask[any_cov] = -3
    return accumulated_delta, accumulated_target_rgb, owner_mask, owner_confidence


def run_anchor_view_pipeline(
    *,
    spec: EditSpec,
    canonical: Dict[str, Any],
    pipeline: Any,
    editor_fn: EditorFn,
    control_provider: Optional[ControlProvider],
    native_res: int,
    backend_name: str,
    editor_mode_label: str,
    editor_extra: Optional[Dict[str, Any]] = None,
):
    """End-to-end runner. Returns a ``BackendResult``.

    The caller is the registered backend function; it just supplies
    ``editor_fn`` / ``control_provider`` / metadata.
    """
    from src.editing.backends.editor_backends import BackendResult  # noqa: PLC0415
    from src.editing.runtime.mask_stack import resolve_canonical_mask  # noqa: PLC0415

    proxy = canonical.get("surface_proxy")
    if proxy is None:
        raise RuntimeError(f"{backend_name} requires canonical['surface_proxy'].")

    # Resolve the static canonical hard mask. Per-anchor live parser/color/
    # landmark layers are resolved inside _process_anchor_with_editor after the
    # anchor render is available.
    final_mask, mask_diag = resolve_canonical_mask(
        spec=spec, canonical=canonical, anchor_rgb=None, anchor_camera=None,
    )
    if not np.any(final_mask):
        raise RuntimeError(
            f"{backend_name}: final canonical mask is empty for "
            f"region={spec.region_name!r} ({mask_diag})"
        )

    anchors = _select_anchors_for_spec(spec, canonical, pipeline)
    device = os.environ.get("FACEGS_DEVICE", "cuda")
    dtype = os.environ.get("FACEGS_DTYPE", "float16")

    uv_h, uv_w = final_mask.shape
    accumulated_delta = np.zeros((uv_h, uv_w, 3), dtype=np.float32)
    accumulated_target_rgb = np.zeros((uv_h, uv_w, 3), dtype=np.float32)
    owner_mask = np.full((uv_h, uv_w), -1, dtype=np.int32)
    owner_confidence = np.zeros((uv_h, uv_w), dtype=np.float32)
    per_anchor_diag: List[Dict[str, Any]] = []
    aggregation_mode = str(spec.anchor_owner_mode)
    collect_for_aggregation = aggregation_mode in {"mean", "median"}
    aggregation_inputs: List[Dict[str, np.ndarray]] = []

    for anchor_idx, anchor in enumerate(anchors):
        uv_delta, uv_coverage, uv_confidence, uv_target_rgb, uv_target_coverage, diag = _process_anchor_with_editor(
            pipeline=pipeline,
            camera=anchor.camera,
            proxy=proxy,
            canonical_mask=final_mask,
            canonical_full=canonical,
            region_name=spec.region_name,
            spec=spec,
            editor_fn=editor_fn,
            control_provider=control_provider,
            native_res=native_res,
            device=device,
            dtype=dtype,
            use_render_only_target=bool(spec.render_only_target),
            editor_extra=editor_extra,
        )
        priority_bonus = max(0.0, 1.0 - 0.03 * float(anchor_idx))
        angle = max(0.0, float(getattr(anchor, "angular_offset_deg", 0.0)))
        view_quality = 1.0 / (1.0 + angle / 90.0)
        score = uv_confidence * float(priority_bonus * view_quality)
        if collect_for_aggregation:
            aggregation_inputs.append({
                "uv_delta": uv_delta,
                "uv_coverage": uv_coverage,
                "uv_target_rgb": uv_target_rgb,
                "score": score,
            })
            deposit = np.zeros_like(uv_coverage, dtype=bool)
            deposited_count = float(score.sum()) / float(max(1, score.size))
        else:
            if aggregation_mode == "primary_plus_fill" and anchor_idx > 0:
                deposit = uv_coverage & (owner_mask < 0)
            else:
                deposit = uv_coverage & (score > owner_confidence)
            if np.any(deposit):
                accumulated_delta[deposit] = uv_delta[deposit]
                accumulated_target_rgb[deposit] = uv_target_rgb[deposit]
                owner_mask[deposit] = anchor_idx
                owner_confidence[deposit] = score[deposit]
            deposited_count = float(np.count_nonzero(deposit))
        diag["image_idx"] = int(anchor.image_idx)
        diag["anchor_priority"] = int(anchor_idx)
        diag["angular_offset_deg"] = float(getattr(anchor, "angular_offset_deg", 0.0))
        diag["owner_score_mean"] = float(np.mean(score[uv_coverage])) if np.any(uv_coverage) else 0.0
        diag["uv_pixels_deposited"] = deposited_count
        per_anchor_diag.append(diag)

    if collect_for_aggregation:
        accumulated_delta, accumulated_target_rgb, owner_mask, owner_confidence = (
            _aggregate_per_anchor_deltas(
                per_anchor=aggregation_inputs,
                mode=aggregation_mode,
                final_mask_shape=(uv_h, uv_w),
            )
        )

    uv_completion_meta: Dict[str, Any] = {"enabled": False, "filled_pixels": 0}
    if _env_flag(
        "FACEGS_FULL_FACE_UV_BASE_COMPLETION",
        _prompt_wants_full_face_base(spec.prompt, spec.region_name),
    ):
        accumulated_delta, owner_mask, uv_completion_meta = _complete_full_face_uv_delta(
            canvas_rgb=np.asarray(canonical["canvas_rgb"]),
            uv_delta_rgb=accumulated_delta,
            final_mask=final_mask,
            owner_mask=owner_mask,
        )
        missing_fill = owner_mask == -2
        if np.any(missing_fill):
            accumulated_target_rgb[missing_fill] = np.clip(
                np.asarray(canonical["canvas_rgb"], dtype=np.float32)[missing_fill]
                + accumulated_delta[missing_fill],
                0.0,
                255.0,
            )

    atlas = None
    if bool(getattr(spec, "makeup_atlas_enabled", False)):
        from src.editing.makeup_atlas import build_makeup_atlas  # noqa: PLC0415

        atlas = build_makeup_atlas(
            uv_delta_rgb=accumulated_delta,
            canonical_target_mask=(final_mask > 0),
            owner_mask=owner_mask,
        )

    keep = (final_mask > 0) & (owner_mask >= -3)
    gated_uv_delta = np.zeros_like(accumulated_delta)
    gated_uv_delta[keep] = accumulated_delta[keep]
    gated_target_rgb = np.clip(
        np.asarray(canonical["canvas_rgb"], dtype=np.float32) + gated_uv_delta,
        0.0,
        255.0,
    )
    direct_model_keep = keep & (owner_mask >= 0)
    if np.any(direct_model_keep):
        gated_target_rgb[direct_model_keep] = accumulated_target_rgb[direct_model_keep]

    diagnostics = {
        "backend": backend_name,
        "editor_mode_label": editor_mode_label,
        "region": spec.region_name,
        "n_anchors": int(spec.n_anchors),
        "anchor_image_ids_override": (
            list(spec.anchor_image_ids) if spec.anchor_image_ids is not None else None
        ),
        "render_only_target": bool(spec.render_only_target),
        "anchor_owner_mode": str(spec.anchor_owner_mode),
        "mask_stack": mask_diag,
        "per_anchor": per_anchor_diag,
        "uv_kept_pixels": int(keep.sum()),
        "uv_target_pixels": int((final_mask > 0).sum()),
        "uv_kept_fraction": (
            float(keep.sum()) / max(1.0, float((final_mask > 0).sum()))
        ),
        "full_face_uv_base_completion": uv_completion_meta,
        "owner_confidence_mean": (
            float(np.mean(owner_confidence[keep])) if np.any(keep) else 0.0
        ),
        "makeup_atlas": (atlas or {}).get("meta") if atlas is not None else None,
        "direct_model_rgb_pixels": int(np.count_nonzero(direct_model_keep)),
    }
    return BackendResult(
        uv_delta_rgb=gated_uv_delta,
        canonical_target_mask=keep.astype(bool),
        uv_target_rgb=gated_target_rgb.astype(np.float32),
        owner_mask=owner_mask,
        diagnostics=diagnostics,
        makeup_atlas=atlas,
    )
