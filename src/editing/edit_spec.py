"""Hand-written canonical-UV edit specification.

This is the user-facing handle on what to edit. There is no LLM compiler:
the user (or a submission script) writes an ``EditSpec`` JSON by hand and
the runtime loads it directly. Every field maps one-to-one to a single
decision the runtime needs to make.

The schema is intentionally flat, but it has grown to expose all of the
multi-source mask layers, edit-conditioning knobs, and the optional
HGS-style refiner described in the comprehensive editing upgrade plan.
Every new field has a project default that reproduces the historical
behavior when omitted from the JSON.

Field groups:

* Identity:        ``region_name``, ``prompt``, ``seed``.
* Backend:         ``editor_mode``, ``n_anchors``, ``anchor_image_ids``.
* Mask stack:      ``use_face_parser``, ``mask_erode_px``, ``mask_dilate_px``,
                   ``mask_color_heuristic``.
* Conditioning:    ``render_only_target``, ``edit_strength``,
                   ``guidance_scale``, ``controlnet_conditioning_scale``,
                   ``prompt_amplify``.
* Refiner:         ``refiner_enabled``, ``refiner_steps``, ``refiner_lr_*``,
                   ``refiner_anchor_*``, ``refiner_densify_every``,
                   ``refiner_n_views``, ``refiner_score_mode``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Editor mode whitelist.
# ---------------------------------------------------------------------------
#
# The "_inpaint" suffix on a mode means "fed image+mask to a SD*Inpaint
# pipeline"; the "_img2img" suffix means "fed cropped ROI as the init image
# to a SD*Img2Img pipeline; the canonical mask is used only as the writeback
# gate, not as a diffusion input".
#
#  gaussian_paint_validator       known-color Gaussian paint (no diffusion).
#  uv_paint_validator             known-pattern UV paint (no diffusion).
#  uv_canvas_paint                deposit a pre-baked UV canvas (no diffusion).
#                                  Reads FACEGS_UV_CANVAS_PATH; respects the
#                                  region mask; treats near-black pixels in
#                                  the input as transparent so cutouts paint
#                                  only their non-background area.
#  ip2p_single_view               diagnostic baseline (no mask).
#  anchor_view_ip2p               production IP2P through shared anchor runner.
#  anchor_view_sdxl_ip2p          SDXL IP2P through shared anchor runner.
#  anchor_view_brushedit          experimental mask-aware BrushEdit backend.
#  anchor_view_flux_kontext       experimental FLUX.1 Kontext backend.
#  anchor_view_diffusion          SDXL inpaint, SDXL native 1024.
#  anchor_view_controlnet_normalbae       SD1.5 + ControlNet-NormalBAE inpaint.
#  anchor_view_controlnet_depth_sd15      SD1.5 + ControlNet-Depth 1.1 inpaint.
#  anchor_view_controlnet_depth_sdxl      SDXL  + ControlNet-Depth      inpaint.
#  anchor_view_controlnet_pp_depth        SD1.5 + ControlNet++ Depth    inpaint.
#  anchor_view_img2img                       SDXL                       img2img.
#  anchor_view_controlnet_normalbae_img2img  SD1.5 + ControlNet-NormalBAE img2img.
#  anchor_view_controlnet_depth_sd15_img2img SD1.5 + ControlNet-Depth 1.1 img2img.
#  anchor_view_controlnet_depth_sdxl_img2img SDXL  + ControlNet-Depth     img2img.
#  anchor_view_controlnet_pp_depth_img2img   SD1.5 + ControlNet++ Depth   img2img.
#  anchor_view_controlnet_ip2p              Realistic Vision V2 + ControlNet-IP2P
#                                            (the diffusers analog of GE's
#                                            "ControlNet-Pix2Pix" Edit mode).
#  anchor_view_controlnet_inpaint_sd15      SD1.5 base + ControlNet-Inpaint
#                                            (the diffusers analog of GE's
#                                            "Delete" mode; replaces the
#                                            depth/normal inpaint trio for
#                                            color-edit intents).
VALID_EDITOR_MODES: Tuple[str, ...] = (
    "gaussian_paint_validator",
    "uv_paint_validator",
    "uv_canvas_paint",
    "ip2p_single_view",
    "anchor_view_ip2p",
    "anchor_view_sdxl_ip2p",
    "anchor_view_brushedit",
    "anchor_view_flux_kontext",
    "anchor_view_diffusion",
    "anchor_view_controlnet_normalbae",
    "anchor_view_controlnet_depth_sd15",
    "anchor_view_controlnet_depth_sdxl",
    "anchor_view_controlnet_pp_depth",
    "anchor_view_img2img",
    "anchor_view_controlnet_normalbae_img2img",
    "anchor_view_controlnet_depth_sd15_img2img",
    "anchor_view_controlnet_depth_sdxl_img2img",
    "anchor_view_controlnet_pp_depth_img2img",
    "anchor_view_controlnet_ip2p",
    "anchor_view_controlnet_inpaint_sd15",
    # Tier 3: per-anchor editor ensemble. The backend dispatches each
    # member backend, collects their UV deltas, and aggregates per-texel
    # using ``ensemble_aggregator``. Members are listed in
    # ``ensemble_members``; recursion (an ensemble of ensembles) is not
    # allowed by validation.
    "anchor_view_ensemble",
)

DEFAULT_EDITOR_MODE = "anchor_view_controlnet_depth_sdxl_img2img"
# Per the comprehensive upgrade plan: multi-anchor is the default. Single-pass
# back-projection from a single anchor blurs at re-render time; three anchors
# with target-aware selection covers the region from enough angles to keep
# spatial frequencies intact. Backends that physically only accept one
# anchor (the IP2P diagnostic baseline used to clamp this to 1) are now
# free to consume more.
DEFAULT_N_ANCHORS = 3

VALID_MASK_COLOR_HEURISTICS: Tuple[str, ...] = (
    "none",
    "vermilion_red",
    "darker_than_skin",
    "highlight",
)

#  lpips_l1:  GaussianEditor-style L1 + LPIPS loss against a cached
#             editor-output supervision target. Default for Tier 1.
#  dds:       reserved for the score-distillation variant.
VALID_REFINER_SCORE_MODES: Tuple[str, ...] = ("lpips_l1", "dds")

VALID_REFINER_QUALITY_PRESETS: Tuple[str, ...] = (
    "none",
    "face_high_quality",
)

VALID_ANCHOR_SCORE_MODES: Tuple[str, ...] = (
    "target_aware",
    "lpips_disagreement",
)

VALID_ANCHOR_OWNER_MODES: Tuple[str, ...] = (
    "best_owner",
    "primary_plus_fill",
    "mean",
    "median",
)

VALID_EDIT_INTENTS: Tuple[str, ...] = ("recolor", "additive", "delete")

VALID_ENSEMBLE_AGGREGATORS: Tuple[str, ...] = (
    "winner_take_all",
    "median",
    "mean",
    "lpips_weighted",
)

VALID_REPROJECTION_FILTERS: Tuple[str, ...] = (
    "nearest",
    "bilinear",
)

VALID_REFINER_SUPERVISION_MODES: Tuple[str, ...] = (
    "diffusion_cache",
    "atlas_distill",
)


_ALLOWED_FIELDS: Tuple[str, ...] = (
    # Identity.
    "region_name",
    "prompt",
    "seed",
    # Backend.
    "editor_mode",
    "n_anchors",
    "anchor_image_ids",
    # Mask stack.
    "use_face_parser",
    "mask_erode_px",
    "mask_dilate_px",
    "mask_color_heuristic",
    # Conditioning.
    "render_only_target",
    "edit_strength",
    "guidance_scale",
    "controlnet_conditioning_scale",
    "prompt_amplify",
    # Refiner.
    "refiner_enabled",
    "refiner_steps",
    "refiner_lr_xyz",
    "refiner_lr_color",
    "refiner_lr_opacity",
    "refiner_lr_scale",
    "refiner_lr_quat",
    "refiner_anchor_xyz",
    "refiner_anchor_scale",
    "refiner_anchor_rot",
    "refiner_anchor_opacity",
    "refiner_anchor_sh",
    "refiner_densify_every",
    "refiner_n_views",
    "refiner_score_mode",
    "refiner_quality_preset",
    "refiner_masked_loss",
    "refiner_ring_loss",
    "refiner_target_bank",
    "refiner_supervision_mode",
    # Tier 1 (GaussianEditor-aligned refiner): L1 + LPIPS loss recipe
    # and iterative editor-refresh cadence.
    "refiner_lambda_l1",
    "refiner_lambda_lpips",
    "refiner_lambda_smooth",
    "refiner_smooth_k",
    "refiner_smooth_max_points",
    "refiner_lpips_net",
    "refiner_per_editing_step",
    "refiner_edit_begin_step",
    "refiner_edit_until_step",
    # Tier 2 (region-restricted densify/prune).
    "refiner_enable_densify",
    "refiner_densify_opacity_threshold",
    "refiner_densify_max_count",
    "refiner_residual_densify_threshold",
    # Tier 2b (LPIPS anchor selection) + Tier 3 (ensemble + dispatcher).
    "anchor_score_mode",
    "anchor_owner_mode",
    "edit_intent",
    "ensemble_members",
    "ensemble_aggregator",
    # Reprojection-quality architecture.
    "reprojection_filter",
    "makeup_atlas_enabled",
)


def _coerce_optional_int_list(value: Any, name: str) -> Optional[Tuple[int, ...]]:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"EditSpec.{name} must be a list of ints or null; got {type(value)!r}.")
    return tuple(int(v) for v in value)


def _coerce_ensemble_members(value: Any) -> Optional[Tuple[str, ...]]:
    """Accept ``None`` or a list of editor-mode strings; coerce to tuple."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError(
            f"EditSpec.ensemble_members must be a list of strings or null; "
            f"got {type(value)!r}."
        )
    out: List[str] = []
    for entry in value:
        if not isinstance(entry, str):
            raise TypeError(
                f"EditSpec.ensemble_members entries must be strings; got "
                f"{type(entry)!r}."
            )
        out.append(entry)
    return tuple(out)


@dataclass(frozen=True)
class EditSpec:
    """Hand-written declaration of an edit. See module docstring."""

    region_name: str
    prompt: str
    seed: int = 42

    editor_mode: str = DEFAULT_EDITOR_MODE
    n_anchors: int = DEFAULT_N_ANCHORS
    anchor_image_ids: Optional[Tuple[int, ...]] = None

    # Mask stack (Phase 0). Defaults are conservative: parser is used when
    # available, no morphology is applied, no color heuristic.
    use_face_parser: bool = True
    mask_erode_px: int = 0
    mask_dilate_px: int = 0
    mask_color_heuristic: str = "none"

    # Conditioning (Phase 1). render_only_target=True turns on the
    # GaussianEditor render-only-target trick. It is opt-in because
    # full-context masked edits preserve facial context better for
    # makeup/recolor prompts. edit_strength,
    # guidance_scale, and controlnet_conditioning_scale fall through
    # to the diffusion helpers; ``-1.0`` means "use the helper's own
    # default" so old specs that don't set these fields keep working.
    render_only_target: bool = False
    edit_strength: float = -1.0
    guidance_scale: float = -1.0
    controlnet_conditioning_scale: float = -1.0
    prompt_amplify: bool = True

    # Refiner (Phase 3). Disabled by default. When enabled, the runtime
    # picks up these knobs after deposition; see ``refiner_score_mode``
    # for the variants we ship.
    refiner_enabled: bool = False
    refiner_steps: int = 400
    refiner_lr_xyz: float = 0.0
    refiner_lr_color: float = 5e-3
    refiner_lr_opacity: float = 5e-3
    refiner_lr_scale: float = 0.0
    refiner_lr_quat: float = 0.0
    refiner_anchor_xyz: float = 1e2
    refiner_anchor_scale: float = 1e1
    refiner_anchor_rot: float = 1e1
    refiner_anchor_opacity: float = 1e1
    refiner_anchor_sh: float = 1.0
    refiner_densify_every: int = 100
    refiner_n_views: int = 16
    # ``score_mode`` selects the refinement loss recipe:
    #   "lpips_l1" - GaussianEditor-aligned L1 + LPIPS (Tier 1 default).
    refiner_score_mode: str = "lpips_l1"
    refiner_quality_preset: str = "none"
    refiner_masked_loss: bool = False
    refiner_ring_loss: float = 0.0
    refiner_target_bank: bool = False
    refiner_supervision_mode: str = "diffusion_cache"
    refiner_lambda_l1: float = 10.0
    refiner_lambda_lpips: float = 10.0
    refiner_lambda_smooth: float = 0.0
    refiner_smooth_k: int = 6
    refiner_smooth_max_points: int = 2048
    refiner_lpips_net: str = "vgg"
    refiner_per_editing_step: int = 10
    refiner_edit_begin_step: int = 0
    refiner_edit_until_step: int = -1

    # Tier 2 (region-restricted densify/prune). Disabled by default
    # because the implementation grows the Gaussian parameter tensors
    # in-place which collides with downstream callers that hold a
    # tensor view; only opt-in callers (typically additive-edit specs
    # like clown_nose) should turn this on.
    refiner_enable_densify: bool = False
    refiner_densify_opacity_threshold: float = 5e-3
    refiner_densify_max_count: int = 5000
    refiner_residual_densify_threshold: float = 0.035

    # Tier 2b: anchor-camera selection mode.
    #   "target_aware" - the existing visible-target-pixel selector.
    #   "lpips_disagreement" - rank candidate cameras by LPIPS between
    #     the current render and the editor's output on that render.
    #     The N anchors with the highest disagreement carry the most
    #     edit signal.
    anchor_score_mode: str = "target_aware"
    anchor_owner_mode: str = "best_owner"

    # Tier 3: edit intent + editor ensemble.
    #   ``edit_intent`` informs the dispatcher of the prompt category:
    #     - "recolor" (default): single-shot bake.
    #     - "additive": typically wants Tier 2 densify on; no fallback
    #       to GE optimisation loop here, but auto-tunes refiner knobs.
    #     - "delete": prefers ControlNet-Inpaint backend.
    #   ``ensemble_members`` lists editor backends to run in parallel
    #   when ``editor_mode == "anchor_view_ensemble"``.
    #   ``ensemble_aggregator`` selects the per-texel aggregation rule.
    edit_intent: str = "recolor"
    ensemble_members: Optional[Tuple[str, ...]] = None
    ensemble_aggregator: str = "winner_take_all"

    # Reprojection-quality architecture. Kept opt-in so historical specs
    # remain byte-for-byte equivalent unless they ask for the new path.
    reprojection_filter: str = "nearest"
    makeup_atlas_enabled: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.region_name, str) or not self.region_name.strip():
            raise ValueError("EditSpec.region_name must be a non-empty string.")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("EditSpec.prompt must be a non-empty string.")
        if self.editor_mode not in VALID_EDITOR_MODES:
            raise ValueError(
                f"EditSpec.editor_mode {self.editor_mode!r} not in {VALID_EDITOR_MODES}."
            )
        if int(self.n_anchors) < 1:
            raise ValueError(
                f"EditSpec.n_anchors must be >= 1; got {self.n_anchors}."
            )
        if self.mask_color_heuristic not in VALID_MASK_COLOR_HEURISTICS:
            raise ValueError(
                f"EditSpec.mask_color_heuristic {self.mask_color_heuristic!r} not in "
                f"{VALID_MASK_COLOR_HEURISTICS}."
            )
        if self.refiner_score_mode not in VALID_REFINER_SCORE_MODES:
            raise ValueError(
                f"EditSpec.refiner_score_mode {self.refiner_score_mode!r} not in "
                f"{VALID_REFINER_SCORE_MODES}."
            )
        if self.refiner_quality_preset not in VALID_REFINER_QUALITY_PRESETS:
            raise ValueError(
                f"EditSpec.refiner_quality_preset {self.refiner_quality_preset!r} not in "
                f"{VALID_REFINER_QUALITY_PRESETS}."
            )
        if self.anchor_score_mode not in VALID_ANCHOR_SCORE_MODES:
            raise ValueError(
                f"EditSpec.anchor_score_mode {self.anchor_score_mode!r} not in "
                f"{VALID_ANCHOR_SCORE_MODES}."
            )
        if self.anchor_owner_mode not in VALID_ANCHOR_OWNER_MODES:
            raise ValueError(
                f"EditSpec.anchor_owner_mode {self.anchor_owner_mode!r} not in "
                f"{VALID_ANCHOR_OWNER_MODES}."
            )
        if self.edit_intent not in VALID_EDIT_INTENTS:
            raise ValueError(
                f"EditSpec.edit_intent {self.edit_intent!r} not in {VALID_EDIT_INTENTS}."
            )
        if self.ensemble_aggregator not in VALID_ENSEMBLE_AGGREGATORS:
            raise ValueError(
                f"EditSpec.ensemble_aggregator {self.ensemble_aggregator!r} not in "
                f"{VALID_ENSEMBLE_AGGREGATORS}."
            )
        if self.reprojection_filter not in VALID_REPROJECTION_FILTERS:
            raise ValueError(
                f"EditSpec.reprojection_filter {self.reprojection_filter!r} not in "
                f"{VALID_REPROJECTION_FILTERS}."
            )
        if self.refiner_supervision_mode not in VALID_REFINER_SUPERVISION_MODES:
            raise ValueError(
                f"EditSpec.refiner_supervision_mode {self.refiner_supervision_mode!r} not in "
                f"{VALID_REFINER_SUPERVISION_MODES}."
            )
        if self.ensemble_members is not None:
            if len(self.ensemble_members) < 2:
                raise ValueError(
                    "EditSpec.ensemble_members must list at least 2 backends "
                    f"when set; got {self.ensemble_members!r}."
                )
            for member in self.ensemble_members:
                if member not in VALID_EDITOR_MODES:
                    raise ValueError(
                        f"EditSpec.ensemble_members entry {member!r} is not in "
                        f"VALID_EDITOR_MODES."
                    )
                if member == "anchor_view_ensemble":
                    raise ValueError(
                        "EditSpec.ensemble_members cannot include "
                        "'anchor_view_ensemble' (no recursive ensembles)."
                    )
        if (
            float(self.refiner_lambda_l1) < 0
            or float(self.refiner_lambda_lpips) < 0
            or float(self.refiner_lambda_smooth) < 0
        ):
            raise ValueError(
                "EditSpec.refiner_lambda_l1 / refiner_lambda_lpips / "
                "refiner_lambda_smooth must be "
                ">= 0; got "
                f"l1={self.refiner_lambda_l1}, lpips={self.refiner_lambda_lpips}, "
                f"smooth={self.refiner_lambda_smooth}."
            )
        if int(self.refiner_smooth_k) < 1:
            raise ValueError(
                f"EditSpec.refiner_smooth_k must be >= 1; got {self.refiner_smooth_k}."
            )
        if int(self.refiner_smooth_max_points) < 2:
            raise ValueError(
                "EditSpec.refiner_smooth_max_points must be >= 2; got "
                f"{self.refiner_smooth_max_points}."
            )
        if int(self.refiner_per_editing_step) <= 0 and self.refiner_supervision_mode != "atlas_distill":
            raise ValueError(
                f"EditSpec.refiner_per_editing_step must be > 0 unless "
                f"refiner_supervision_mode='atlas_distill'; got "
                f"{self.refiner_per_editing_step}."
            )
        if int(self.refiner_edit_begin_step) < 0:
            raise ValueError(
                f"EditSpec.refiner_edit_begin_step must be >= 0; got "
                f"{self.refiner_edit_begin_step}."
            )
        if self.refiner_enabled and self.editor_mode == "ip2p_single_view":
            raise ValueError(
                "EditSpec.refiner_enabled is incompatible with editor_mode "
                "'ip2p_single_view': IP2P does not produce a usable score "
                "function for the iterative refiner."
            )
        if int(self.mask_erode_px) < 0 or int(self.mask_dilate_px) < 0:
            raise ValueError(
                "EditSpec.mask_erode_px / mask_dilate_px must be >= 0; got "
                f"erode={self.mask_erode_px}, dilate={self.mask_dilate_px}."
            )
        if int(self.refiner_steps) < 0:
            raise ValueError(
                f"EditSpec.refiner_steps must be >= 0; got {self.refiner_steps}."
            )
        if int(self.refiner_n_views) < 1:
            raise ValueError(
                f"EditSpec.refiner_n_views must be >= 1; got {self.refiner_n_views}."
            )
        if int(self.refiner_densify_every) < 1:
            raise ValueError(
                f"EditSpec.refiner_densify_every must be >= 1; got "
                f"{self.refiner_densify_every}."
            )
        if self.anchor_image_ids is not None:
            if len(self.anchor_image_ids) == 0:
                raise ValueError(
                    "EditSpec.anchor_image_ids must be null or non-empty."
                )
            if any(int(v) < 0 for v in self.anchor_image_ids):
                raise ValueError(
                    "EditSpec.anchor_image_ids must be non-negative integers."
                )
    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "region_name": self.region_name,
            "prompt": self.prompt,
            "seed": int(self.seed),
            "editor_mode": self.editor_mode,
            "n_anchors": int(self.n_anchors),
            "anchor_image_ids": (
                list(int(v) for v in self.anchor_image_ids)
                if self.anchor_image_ids is not None
                else None
            ),
            "use_face_parser": bool(self.use_face_parser),
            "mask_erode_px": int(self.mask_erode_px),
            "mask_dilate_px": int(self.mask_dilate_px),
            "mask_color_heuristic": self.mask_color_heuristic,
            "render_only_target": bool(self.render_only_target),
            "edit_strength": float(self.edit_strength),
            "guidance_scale": float(self.guidance_scale),
            "controlnet_conditioning_scale": float(self.controlnet_conditioning_scale),
            "prompt_amplify": bool(self.prompt_amplify),
            "refiner_enabled": bool(self.refiner_enabled),
            "refiner_steps": int(self.refiner_steps),
            "refiner_lr_xyz": float(self.refiner_lr_xyz),
            "refiner_lr_color": float(self.refiner_lr_color),
            "refiner_lr_opacity": float(self.refiner_lr_opacity),
            "refiner_lr_scale": float(self.refiner_lr_scale),
            "refiner_lr_quat": float(self.refiner_lr_quat),
            "refiner_anchor_xyz": float(self.refiner_anchor_xyz),
            "refiner_anchor_scale": float(self.refiner_anchor_scale),
            "refiner_anchor_rot": float(self.refiner_anchor_rot),
            "refiner_anchor_opacity": float(self.refiner_anchor_opacity),
            "refiner_anchor_sh": float(self.refiner_anchor_sh),
            "refiner_densify_every": int(self.refiner_densify_every),
            "refiner_n_views": int(self.refiner_n_views),
            "refiner_score_mode": self.refiner_score_mode,
            "refiner_quality_preset": self.refiner_quality_preset,
            "refiner_masked_loss": bool(self.refiner_masked_loss),
            "refiner_ring_loss": float(self.refiner_ring_loss),
            "refiner_target_bank": bool(self.refiner_target_bank),
            "refiner_supervision_mode": self.refiner_supervision_mode,
            "refiner_lambda_l1": float(self.refiner_lambda_l1),
            "refiner_lambda_lpips": float(self.refiner_lambda_lpips),
            "refiner_lambda_smooth": float(self.refiner_lambda_smooth),
            "refiner_smooth_k": int(self.refiner_smooth_k),
            "refiner_smooth_max_points": int(self.refiner_smooth_max_points),
            "refiner_lpips_net": self.refiner_lpips_net,
            "refiner_per_editing_step": int(self.refiner_per_editing_step),
            "refiner_edit_begin_step": int(self.refiner_edit_begin_step),
            "refiner_edit_until_step": int(self.refiner_edit_until_step),
            "refiner_enable_densify": bool(self.refiner_enable_densify),
            "refiner_densify_opacity_threshold": float(self.refiner_densify_opacity_threshold),
            "refiner_densify_max_count": int(self.refiner_densify_max_count),
            "refiner_residual_densify_threshold": float(self.refiner_residual_densify_threshold),
            "anchor_score_mode": self.anchor_score_mode,
            "anchor_owner_mode": self.anchor_owner_mode,
            "edit_intent": self.edit_intent,
            "ensemble_members": (
                list(self.ensemble_members) if self.ensemble_members is not None else None
            ),
            "ensemble_aggregator": self.ensemble_aggregator,
            "reprojection_filter": self.reprojection_filter,
            "makeup_atlas_enabled": bool(self.makeup_atlas_enabled),
        }
        return out

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EditSpec":
        if not isinstance(payload, dict):
            raise TypeError(f"EditSpec.from_dict expects a dict, got {type(payload)!r}.")
        unknown = set(payload) - set(_ALLOWED_FIELDS)
        if unknown:
            raise ValueError(
                f"EditSpec JSON has unsupported fields: {sorted(unknown)}. "
                f"Supported fields: {sorted(_ALLOWED_FIELDS)}."
            )
        anchor_ids = _coerce_optional_int_list(
            payload.get("anchor_image_ids"), "anchor_image_ids"
        )
        return cls(
            region_name=str(payload["region_name"]),
            prompt=str(payload["prompt"]),
            seed=int(payload.get("seed", 42)),
            editor_mode=str(payload.get("editor_mode", DEFAULT_EDITOR_MODE)),
            n_anchors=int(payload.get("n_anchors", DEFAULT_N_ANCHORS)),
            anchor_image_ids=anchor_ids,
            use_face_parser=bool(payload.get("use_face_parser", True)),
            mask_erode_px=int(payload.get("mask_erode_px", 0)),
            mask_dilate_px=int(payload.get("mask_dilate_px", 0)),
            mask_color_heuristic=str(payload.get("mask_color_heuristic", "none")),
            render_only_target=bool(payload.get("render_only_target", False)),
            edit_strength=float(payload.get("edit_strength", -1.0)),
            guidance_scale=float(payload.get("guidance_scale", -1.0)),
            controlnet_conditioning_scale=float(
                payload.get("controlnet_conditioning_scale", -1.0)
            ),
            prompt_amplify=bool(payload.get("prompt_amplify", True)),
            refiner_enabled=bool(payload.get("refiner_enabled", False)),
            refiner_steps=int(payload.get("refiner_steps", 400)),
            refiner_lr_xyz=float(payload.get("refiner_lr_xyz", 0.0)),
            refiner_lr_color=float(payload.get("refiner_lr_color", 5e-3)),
            refiner_lr_opacity=float(payload.get("refiner_lr_opacity", 5e-3)),
            refiner_lr_scale=float(payload.get("refiner_lr_scale", 0.0)),
            refiner_lr_quat=float(payload.get("refiner_lr_quat", 0.0)),
            refiner_anchor_xyz=float(payload.get("refiner_anchor_xyz", 1e2)),
            refiner_anchor_scale=float(payload.get("refiner_anchor_scale", 1e1)),
            refiner_anchor_rot=float(payload.get("refiner_anchor_rot", 1e1)),
            refiner_anchor_opacity=float(payload.get("refiner_anchor_opacity", 1e1)),
            refiner_anchor_sh=float(payload.get("refiner_anchor_sh", 1.0)),
            refiner_densify_every=int(payload.get("refiner_densify_every", 100)),
            refiner_n_views=int(payload.get("refiner_n_views", 16)),
            refiner_score_mode=str(payload.get("refiner_score_mode", "lpips_l1")),
            refiner_quality_preset=str(payload.get("refiner_quality_preset", "none")),
            refiner_masked_loss=bool(payload.get("refiner_masked_loss", False)),
            refiner_ring_loss=float(payload.get("refiner_ring_loss", 0.0)),
            refiner_target_bank=bool(payload.get("refiner_target_bank", False)),
            refiner_supervision_mode=str(payload.get("refiner_supervision_mode", "diffusion_cache")),
            refiner_lambda_l1=float(payload.get("refiner_lambda_l1", 10.0)),
            refiner_lambda_lpips=float(payload.get("refiner_lambda_lpips", 10.0)),
            refiner_lambda_smooth=float(payload.get("refiner_lambda_smooth", 0.0)),
            refiner_smooth_k=int(payload.get("refiner_smooth_k", 6)),
            refiner_smooth_max_points=int(payload.get("refiner_smooth_max_points", 2048)),
            refiner_lpips_net=str(payload.get("refiner_lpips_net", "vgg")),
            refiner_per_editing_step=int(payload.get("refiner_per_editing_step", 10)),
            refiner_edit_begin_step=int(payload.get("refiner_edit_begin_step", 0)),
            refiner_edit_until_step=int(payload.get("refiner_edit_until_step", -1)),
            refiner_enable_densify=bool(payload.get("refiner_enable_densify", False)),
            refiner_densify_opacity_threshold=float(
                payload.get("refiner_densify_opacity_threshold", 5e-3)
            ),
            refiner_densify_max_count=int(payload.get("refiner_densify_max_count", 5000)),
            refiner_residual_densify_threshold=float(
                payload.get("refiner_residual_densify_threshold", 0.035)
            ),
            anchor_score_mode=str(payload.get("anchor_score_mode", "target_aware")),
            anchor_owner_mode=str(payload.get("anchor_owner_mode", "best_owner")),
            edit_intent=str(payload.get("edit_intent", "recolor")),
            ensemble_members=_coerce_ensemble_members(payload.get("ensemble_members")),
            ensemble_aggregator=str(payload.get("ensemble_aggregator", "winner_take_all")),
            reprojection_filter=str(payload.get("reprojection_filter", "nearest")),
            makeup_atlas_enabled=bool(payload.get("makeup_atlas_enabled", False)),
        )


def load_edit_spec(path: Path | str) -> EditSpec:
    """Load and validate a hand-written EditSpec JSON."""
    text = Path(path).read_text(encoding="utf-8")
    return EditSpec.from_dict(json.loads(text))


def validate_against_bundle(spec: EditSpec, canonical: Dict[str, Any]) -> None:
    """Fail loudly if ``spec.region_name`` is not present as a HARD canonical mask.

    The hard editability bundle is what the runtime gates writeback against.
    Soft bundles are not consulted by the new pipeline; if a region only
    exists as a soft mask, the spec is invalid.
    """
    hard = canonical.get("editability_hard")
    if not isinstance(hard, dict):
        raise KeyError(
            "Canonical bundle is missing 'editability_hard'. The minimal pipeline "
            "requires hard binary region masks; rebuild the bundle."
        )
    from src.editing.runtime.region_masks import (  # noqa: PLC0415 - runtime import to avoid cycle
        composite_components,
        composite_region_names,
        is_supported_region,
    )
    if not is_supported_region(canonical, spec.region_name):
        available = sorted(hard.keys())
        composites = composite_region_names()
        components = composite_components(spec.region_name)
        if components:
            raise KeyError(
                f"EditSpec.region_name {spec.region_name!r} is a composite of "
                f"{components} but none of those components are present in "
                f"canonical editability_hard. Available regions: {available}; "
                f"known composites: {composites}."
            )
        raise KeyError(
            f"EditSpec.region_name {spec.region_name!r} not in canonical "
            f"editability_hard and is not a known composite. Available "
            f"regions: {available}; known composites: {composites}."
        )
