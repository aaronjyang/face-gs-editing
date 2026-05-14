from __future__ import annotations
"""Build per-region float editability maps in [0, 1] over UV.

An editability map for region `R` is the single source of truth for "how
freely can this texel be edited as part of region R". It is the product of:
  - structural support from the FLAME part atlas (mesh-native),
  - parser-derived skin / hair / region gating,
  - multi-view parser reliability (low entropy, high support),
  - canonical alpha and confidence (we must have a texel here),
  - seam-aware shrinkage (stay away from UV seams),
  - unstable-center suppression (eyeballs, lip interior, etc.).

The output is a dict[region_name -> float32 [H, W]].

The per-region UV layout follows FLAME (Li et al., 2017) via the VHAP
asset pack; the parser gating expects the LaPa / BiSeNet label contract
defined in :mod:`src.face.face_parsing`.

References (see ``THIRD_PARTY_NOTICES.md``):
- FLAME (Li et al., SIGGRAPH Asia 2017) - UV partitioning and part atlas.
- BiSeNet / LaPa - parser label contract for the gating step.
"""

from dataclasses import dataclass, field
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

from src.face.flame_part_atlas import FlamePartAtlas
from src.face.uv_islands import UvIslandMap, smooth_within_islands


# Classes expected from the parser (LaPa anatomical convention).
PARSER_CLASSES: Sequence[str] = (
    "background",
    "skin",
    "left_brow",
    "right_brow",
    "left_eye",
    "right_eye",
    "nose",
    "upper_lip",
    "inner_mouth",
    "lower_lip",
    "hair",
)


@dataclass(frozen=True)
class EditabilityConfig:
    entropy_reliable: float = 1.3          # entropy below which a texel is reliable
    support_reliable: float = 1.5          # minimum accumulated view weight
    seam_shrink: float = 1.0               # seam band penalty strength
    unstable_smooth_sigma: float = 2.0     # px blur of unstable-center penalty
    skin_soft_floor: float = 0.0           # don't zero-out texels slightly off-skin for non-skin classes
    # Soft-map parser floors. Bumped from 0.1 to 0.4 because the soft map is the
    # blend weight used downstream by canonical_uv_delta_refinement; floors near
    # 0.1 force lips/brows soft peaks below the structural-times-confidence
    # product can lift them, killing the writeback blend.
    parser_brow_floor: float = 0.4
    parser_lips_floor: float = 0.4
    min_weight: float = 1e-4               # values below get clamped to 0
    # Hard-eligibility thresholds. The hard mask is binary by construction and
    # answers "is this texel editable at all"; the soft map answers "how much
    # do we trust the writeback here". Decoupling them removes the 0.5 magic
    # cliff in `_editability_sanity_gate` and `hard_composite_full_uv`.
    hard_structural_floor: float = 0.25
    hard_alpha_floor: float = 0.5
    hard_conf_floor: float = 0.2
    hard_reliability_floor: float = 0.3
    hard_seam_ceiling: float = 0.7         # seam_band must be < this
    hard_unstable_ceiling: float = 0.5     # unstable must be < this
    hard_parser_floor: float = 0.25        # min parser_term for parser-limited regions
    hard_skin_floor: float = 0.25          # min skin_gate for non-lip regions


@dataclass(frozen=True)
class EditabilityBundle:
    editability: Dict[str, np.ndarray] = field(default_factory=dict)
    hard_editability: Dict[str, np.ndarray] = field(default_factory=dict)
    reliability: np.ndarray = None                   # type: ignore[assignment]
    seam_factor: np.ndarray = None                   # type: ignore[assignment]
    unstable_factor: np.ndarray = None               # type: ignore[assignment]


# Regions exposed to the editor. `face` and `preserve` are auxiliary.
REGION_NAMES: Sequence[str] = (
    "face",
    "forehead",
    "central_forehead",
    "cheeks",
    "left_cheek",
    "right_cheek",
    "temples",
    "left_temple",
    "right_temple",
    "under_eye",
    "left_under_eye",
    "right_under_eye",
    "nose",
    "lips",
    "chin",
    "brows",
    "left_brow",
    "right_brow",
    "preserve",
)


def _safe_clip(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def _reliability_map(parser_uv: Mapping[str, np.ndarray], config: EditabilityConfig) -> np.ndarray:
    entropy = parser_uv.get("entropy_map")
    support = parser_uv.get("support_map")
    if entropy is None or support is None:
        return np.ones((1, 1), dtype=np.float32)
    entropy_score = np.exp(-np.maximum(entropy - 0.0, 0.0) / max(config.entropy_reliable, 1e-4))
    support_score = np.clip(support / max(config.support_reliable, 1e-4), 0.0, 1.0)
    return _safe_clip(entropy_score * support_score)


def _unstable_factor(
    parts: Mapping[str, np.ndarray],
    parser_probs: Mapping[str, np.ndarray],
    islands: UvIslandMap,
    config: EditabilityConfig,
) -> np.ndarray:
    unstable = parts.get("unstable_center", None)
    if unstable is None:
        h, w = islands.island_index.shape
        unstable = np.zeros((h, w), dtype=np.float32)
    inner_mouth = parser_probs.get("inner_mouth")
    left_eye = parser_probs.get("left_eye")
    right_eye = parser_probs.get("right_eye")
    aggregate = unstable.astype(np.float32, copy=True)
    for arr in (inner_mouth, left_eye, right_eye):
        if arr is not None:
            aggregate = np.maximum(aggregate, arr.astype(np.float32))
    if config.unstable_smooth_sigma > 0.0:
        aggregate = smooth_within_islands(aggregate, config.unstable_smooth_sigma, islands)
    return _safe_clip(aggregate)


def _skin_gate(parser_probs: Mapping[str, np.ndarray], floor: float) -> np.ndarray:
    skin = parser_probs.get("skin")
    hair = parser_probs.get("hair")
    if skin is None:
        return np.ones((1, 1), dtype=np.float32)
    skin_f = skin.astype(np.float32)
    if hair is not None:
        skin_f = skin_f * (1.0 - hair.astype(np.float32))
    return _safe_clip(np.maximum(skin_f, floor))


def _parser_region_term(
    region: str,
    parser_probs: Mapping[str, np.ndarray],
    config: EditabilityConfig,
) -> np.ndarray:
    """Multiplicative parser term for regions whose visual cue is strong
    (lips, brows)."""
    if region in ("lips",):
        upper = parser_probs.get("upper_lip")
        lower = parser_probs.get("lower_lip")
        if upper is None and lower is None:
            return np.ones((1, 1), dtype=np.float32)
        lip = np.zeros_like(upper if upper is not None else lower)
        if upper is not None:
            lip = np.maximum(lip, upper.astype(np.float32))
        if lower is not None:
            lip = np.maximum(lip, lower.astype(np.float32))
        return _safe_clip(np.maximum(lip, config.parser_lips_floor))
    if region in ("brows", "left_brow", "right_brow"):
        if region == "left_brow":
            brow = parser_probs.get("left_brow")
        elif region == "right_brow":
            brow = parser_probs.get("right_brow")
        else:
            lb = parser_probs.get("left_brow")
            rb = parser_probs.get("right_brow")
            if lb is None and rb is None:
                brow = None
            else:
                brow = np.maximum(
                    (lb if lb is not None else np.zeros_like(rb)).astype(np.float32),
                    (rb if rb is not None else np.zeros_like(lb)).astype(np.float32),
                )
        if brow is None:
            return np.ones((1, 1), dtype=np.float32)
        return _safe_clip(np.maximum(brow, config.parser_brow_floor))
    return np.ones((1, 1), dtype=np.float32)


def _region_structural_part(
    region: str,
    parts: Mapping[str, np.ndarray],
) -> np.ndarray:
    # Direct atlas part with the same name wherever possible. For brows we
    # anchor the structural support at the forehead/eye boundary area.
    if region == "preserve":
        face = parts.get("face")
        if face is None:
            return np.zeros((1, 1), dtype=np.float32)
        return _safe_clip(1.0 - face.astype(np.float32))
    if region in ("brows", "left_brow", "right_brow"):
        forehead = parts.get("forehead")
        eye = parts.get("eye_region")
        if forehead is None and eye is None:
            return np.ones((1, 1), dtype=np.float32)
        fh = forehead.astype(np.float32) if forehead is not None else np.zeros_like(eye, dtype=np.float32)
        er = eye.astype(np.float32) if eye is not None else np.zeros_like(fh, dtype=np.float32)
        return _safe_clip(np.maximum(fh, er))
    part = parts.get(region)
    if part is None:
        return np.zeros((1, 1), dtype=np.float32)
    return _safe_clip(part.astype(np.float32))


def _broadcast_to(arr: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Broadcast a (1, 1) sentinel or matching-shape array to ``shape``."""
    if arr.shape == shape:
        return arr
    return np.broadcast_to(arr, shape).astype(arr.dtype, copy=False)


def build_editability_bundle(
    atlas: FlamePartAtlas,
    parser_uv: Mapping[str, np.ndarray],
    parser_probs: Mapping[str, np.ndarray],
    canonical_alpha: np.ndarray,
    canonical_confidence: np.ndarray,
    islands: UvIslandMap,
    config: EditabilityConfig = EditabilityConfig(),
) -> EditabilityBundle:
    reliability = _reliability_map(parser_uv, config)
    unstable = _unstable_factor(atlas.uv_parts, parser_probs, islands, config)
    skin_gate = _skin_gate(parser_probs, config.skin_soft_floor)
    seam_band = islands.seam_band.astype(np.float32)
    seam_factor = _safe_clip(1.0 - config.seam_shrink * seam_band)
    alpha = _safe_clip(canonical_alpha.astype(np.float32))
    conf = _safe_clip(canonical_confidence.astype(np.float32))

    base = alpha * conf * reliability * seam_factor * (1.0 - unstable)

    # Canonical full-resolution shape we expect every per-pixel array to share.
    # Most inputs are HxW; the helpers above can return (1, 1) sentinels when a
    # parser class or skin/hair channel is unavailable.
    shape = alpha.shape

    # Broadcast any sentinel maps up to full HxW so downstream comparisons work.
    reliability_full = _broadcast_to(reliability, shape)
    unstable_full = _broadcast_to(unstable, shape)
    skin_gate_full = _broadcast_to(skin_gate, shape)

    # Hard-eligibility base predicate (binary). A texel is in the hard base set
    # if it has real view coverage, isn't on a UV seam, isn't on the unstable
    # eyeball/inner-mouth region, and isn't a parser-low-reliability texel.
    hard_base = (
        (alpha >= config.hard_alpha_floor)
        & (conf >= config.hard_conf_floor)
        & (reliability_full >= config.hard_reliability_floor)
        & (seam_band < config.hard_seam_ceiling)
        & (unstable_full < config.hard_unstable_ceiling)
    )

    editability: Dict[str, np.ndarray] = {}
    hard_editability: Dict[str, np.ndarray] = {}

    for region in REGION_NAMES:
        structural = _region_structural_part(region, atlas.uv_parts)
        if region == "preserve":
            out = _safe_clip(structural * (1.0 - unstable) * alpha)
            structural_full = _broadcast_to(structural, shape)
            hard = (structural_full > config.hard_structural_floor) & (alpha >= config.hard_alpha_floor)
        else:
            parser_term = _parser_region_term(region, parser_probs, config)
            gate = skin_gate if region not in ("lips",) else np.ones_like(skin_gate)
            out = structural * parser_term * gate * base
            out = _safe_clip(out)

            structural_full = _broadcast_to(structural, shape)
            parser_term_full = _broadcast_to(parser_term, shape)
            region_hard = (structural_full > config.hard_structural_floor) & hard_base
            if region in ("lips", "brows", "left_brow", "right_brow"):
                # Parser-limited regions: require the parser to be confident.
                # The floor here is independent from the soft-map ``parser_*_floor``.
                region_hard &= (parser_term_full >= config.hard_parser_floor)
            if region not in ("lips",):
                region_hard &= (skin_gate_full >= config.hard_skin_floor)
            hard = region_hard
        out[out < config.min_weight] = 0.0
        editability[region] = out.astype(np.float32)
        hard_editability[region] = hard.astype(np.uint8)

    return EditabilityBundle(
        editability=editability,
        hard_editability=hard_editability,
        reliability=reliability.astype(np.float32),
        seam_factor=seam_factor.astype(np.float32),
        unstable_factor=unstable.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Runtime mask composition (Phase 0): structural mask plus optional gates.
# ---------------------------------------------------------------------------


def compose_final_hard_mask(
    *,
    canonical: Mapping[str, object],
    region_name: str,
    use_face_parser: bool,
    extra_layers: Sequence[np.ndarray] | None = None,
    erode_px: int = 0,
    dilate_px: int = 0,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Compose the runtime hard write-gate from canonical support layers.

    Args:
        canonical: the canonical bundle dict.
        region_name: FLAME region (mandatory L0 layer).
        use_face_parser: AND in the parser-derived hard mask if present.
            We treat ``editability_hard[region]`` as already including
            the parser term (because ``build_editability_bundle`` folds
            it in when parser_uv is available); when parser was disabled
            at build time, ``use_face_parser`` is a no-op.
        extra_layers: additional binary masks, for example a color
            heuristic already projected to UV.
        erode_px / dilate_px: UV-island-aware morphology.

    Returns:
        ``(final_mask, diagnostics)`` where ``final_mask`` is a uint8
        ``[Hu, Wu]`` 0/1 array and diagnostics records per-layer pixel
        counts.
    """
    diag: Dict[str, object] = {
        "region": region_name,
        "use_face_parser": bool(use_face_parser),
        "erode_px": int(erode_px),
        "dilate_px": int(dilate_px),
        "layers": {},
    }
    hard_dict = canonical.get("editability_hard")
    if not isinstance(hard_dict, dict):
        raise KeyError("canonical bundle is missing 'editability_hard'.")
    # Resolve atomic and composite regions (e.g. ``"face_inclusive"``) through
    # the shared resolver so a canonical bundle does not need to be rebuilt to
    # support new composites.
    from src.editing.runtime.region_masks import (  # noqa: PLC0415 - runtime import to avoid cycle
        composite_components,
        is_composite_region,
        resolve_region_hard_mask,
    )
    base = resolve_region_hard_mask(canonical, region_name)
    diag["layers"]["L0_flame"] = int(base.sum())
    if is_composite_region(region_name):
        diag["composite_components"] = list(composite_components(region_name))

    final = base.astype(bool)

    if extra_layers:
        for idx, layer in enumerate(extra_layers):
            if layer is None:
                continue
            mask = (np.asarray(layer) > 0).astype(bool)
            if mask.shape != final.shape:
                diag["layers"][f"L_extra_{idx}_skipped_shape_mismatch"] = list(mask.shape)
                continue
            final = final & mask
            diag["layers"][f"L_extra_{idx}"] = int(mask.sum())

    if erode_px > 0 or dilate_px > 0:
        from src.face.uv_islands import (  # noqa: PLC0415 - lazy
            compute_uv_islands,
            dilate_in_islands,
            erode_in_islands,
        )

        # Approximate islands via the canonical face mask if available.
        face = canonical.get("face_mask")
        if isinstance(face, np.ndarray) and face.shape == final.shape:
            face_index_map = np.where(face > 0, 0, -1).astype(np.int32)
            islands = compute_uv_islands(face_index_map, seam_radius=2)
            arr = final.astype(np.float32)
            if erode_px > 0:
                arr = erode_in_islands(arr, int(erode_px), islands)
            if dilate_px > 0:
                arr = dilate_in_islands(arr, int(dilate_px), islands)
            final = arr > 0.5
            diag["layers"]["L4_morph"] = int(final.sum())

    final_u8 = final.astype(np.uint8)
    if not np.any(final_u8) and np.any(base):
        diag["fallback"] = "all-layers-empty"
        final_u8 = base.astype(np.uint8)
    diag["layers"]["final"] = int(final_u8.sum())
    return final_u8, diag
