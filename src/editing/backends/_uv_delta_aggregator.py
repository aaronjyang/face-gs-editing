"""Per-texel UV-delta aggregator for the editor ensemble (Tier 3a).

Given a list of :class:`BackendResult`-style ``uv_delta_rgb`` arrays
produced by independent backends on the same edit spec, the aggregator
combines them into a single canonical UV delta. Three strategies:

* ``"winner_take_all"`` (default): choose exactly one backend per texel,
  using member score/coverage as confidence. This keeps the production
  path aligned with FaceGS' one-authoritative-owner philosophy.
* ``"median"``: per-texel, per-channel median across members.
  Robust to single-backend failure modes (one bleed-prone backend
  contributes one outlier vote that the median ignores). Matches the
  Tier 3 "robust ensemble" recipe.
* ``"mean"``: per-texel, per-channel mean of the members that wrote to
  that texel (members whose ``canonical_target_mask`` is False at a
  texel are excluded; if no member wrote, the output texel is zero).
* ``"lpips_weighted"``: per-member weight = inverse LPIPS between the
  rendered anchor and the edited anchor on that backend - i.e. the
  more the editor disagreed with the render, the stronger its vote.
  Falls back to "mean" when LPIPS scores are unavailable.

The aggregator does NOT depend on torch; LPIPS scores must be supplied
by the caller as a list of floats. ``owner_mask`` is set to the index
of the member whose output is closest (in L2) to the aggregated value
at each texel; this preserves the single-owner semantic for downstream
diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


VALID_AGGREGATORS = ("winner_take_all", "median", "mean", "lpips_weighted")


@dataclass
class EnsembleMember:
    """A single backend's output, packaged for the aggregator.

    Attributes:
        name: Editor mode name (for diagnostics + the output owner_mask).
        uv_delta_rgb: ``[Hu, Wu, 3]`` float32 delta. Same convention as
            :class:`BackendResult.uv_delta_rgb`.
        canonical_target_mask: ``[Hu, Wu]`` bool. Texels the member
            actually wrote to. The aggregator AND's this across members
            for the final output mask under the ``"mean"`` strategy.
        lpips_score: Optional float used by the ``"lpips_weighted"``
            strategy. Higher score = stronger edit signal = larger
            weight. Pass None for members where LPIPS could not be
            computed; aggregator gracefully degrades to "mean".
    """

    name: str
    uv_delta_rgb: np.ndarray
    canonical_target_mask: np.ndarray
    lpips_score: Optional[float] = None


@dataclass
class AggregatedDelta:
    """Output of :func:`aggregate_uv_deltas`."""

    uv_delta_rgb: np.ndarray
    canonical_target_mask: np.ndarray
    owner_mask: np.ndarray
    diagnostics: Dict[str, Any]


def _validate_members(members: Sequence[EnsembleMember]) -> None:
    if len(members) < 2:
        raise ValueError(
            f"aggregate_uv_deltas requires >=2 members; got {len(members)}."
        )
    base_shape = members[0].uv_delta_rgb.shape
    base_mask_shape = members[0].canonical_target_mask.shape
    if base_shape[-1] != 3:
        raise ValueError(
            f"uv_delta_rgb must have 3 channels; got shape {base_shape}."
        )
    for i, m in enumerate(members[1:], start=1):
        if m.uv_delta_rgb.shape != base_shape:
            raise ValueError(
                f"member {i} ({m.name!r}) uv_delta_rgb shape {m.uv_delta_rgb.shape} "
                f"!= member 0 shape {base_shape}."
            )
        if m.canonical_target_mask.shape != base_mask_shape:
            raise ValueError(
                f"member {i} ({m.name!r}) canonical_target_mask shape "
                f"{m.canonical_target_mask.shape} != member 0 shape {base_mask_shape}."
            )


def _stacked_arrays(members: Sequence[EnsembleMember]):
    """Stack per-member uv_delta and mask into ``[K, H, W, 3]``/``[K, H, W]`` arrays."""
    deltas = np.stack([m.uv_delta_rgb.astype(np.float32) for m in members], axis=0)
    masks = np.stack(
        [m.canonical_target_mask.astype(bool) for m in members], axis=0
    )
    return deltas, masks


def _compute_owner_mask(deltas: np.ndarray, agg: np.ndarray) -> np.ndarray:
    """For each texel, return the member index whose delta is closest (L2) to ``agg``.

    ``deltas`` has shape ``[K, H, W, 3]``; ``agg`` has shape ``[H, W, 3]``.
    Returns int8 ``[H, W]`` (use int8 to keep the saved owner-mask PNG
    palette simple downstream).
    """
    diff = deltas - agg[None, ...]
    # Squared L2 over the channel axis -> [K, H, W].
    sq = np.einsum("khwc,khwc->khw", diff, diff)
    return np.argmin(sq, axis=0).astype(np.int16)


def _member_scores(members: Sequence[EnsembleMember], deltas: np.ndarray) -> np.ndarray:
    scores = np.asarray(
        [
            float(m.lpips_score) if m.lpips_score is not None else float("nan")
            for m in members
        ],
        dtype=np.float32,
    )
    if np.any(np.isnan(scores)):
        # Fall back to each member's overall UV-delta RMS. This is a
        # confidence proxy, not an averaging weight.
        scores = np.sqrt(np.mean(deltas.astype(np.float32) ** 2, axis=(1, 2, 3)))
    scores = np.maximum(scores.astype(np.float32), 0.0)
    if not np.any(scores > 0.0):
        scores = np.ones_like(scores, dtype=np.float32)
    return scores


def aggregate_uv_deltas(
    *,
    members: Sequence[EnsembleMember],
    aggregator: str = "median",
) -> AggregatedDelta:
    """Combine per-member UV deltas into a single canonical UV delta.

    The output shape and dtype match the inputs (``[H, W, 3]`` float32
    delta, ``[H, W]`` bool mask, ``[H, W]`` int16 owner). Diagnostics
    record per-member coverage and (when available) LPIPS scores.
    """
    if aggregator not in VALID_AGGREGATORS:
        raise ValueError(
            f"aggregator {aggregator!r} not in {VALID_AGGREGATORS}."
        )
    _validate_members(members)
    deltas, masks = _stacked_arrays(members)
    K, H, W, _ = deltas.shape

    union_mask = masks.any(axis=0)  # [H, W]
    intersection_mask = masks.all(axis=0)  # [H, W]

    if aggregator == "winner_take_all":
        scores = _member_scores(members, deltas)
        confidence = masks.astype(np.float32) * scores[:, None, None]
        owner_mask = np.argmax(confidence, axis=0).astype(np.int16)
        any_cov = confidence.max(axis=0) > 0.0
        yy, xx = np.indices((H, W))
        agg = deltas[owner_mask, yy, xx].astype(np.float32)
        agg[~any_cov] = 0.0
        out_mask = union_mask
        weights_used = None
    elif aggregator == "median":
        agg = np.median(deltas, axis=0).astype(np.float32)
        out_mask = union_mask
        weights_used: Optional[List[float]] = None
    elif aggregator == "mean":
        # Weighted only by per-member coverage; normalise per-texel.
        cov = masks.astype(np.float32)
        denom = cov.sum(axis=0).clip(min=1.0)  # [H, W]
        weighted = deltas * cov[..., None]
        agg = (weighted.sum(axis=0) / denom[..., None]).astype(np.float32)
        # If no member wrote at a texel, force the delta to zero.
        any_cov = (cov.sum(axis=0) > 0)[..., None]
        agg = np.where(any_cov, agg, 0.0).astype(np.float32)
        out_mask = union_mask
        weights_used = None
    else:  # lpips_weighted
        scores = [
            float(m.lpips_score) if m.lpips_score is not None else float("nan")
            for m in members
        ]
        if any(np.isnan(scores)):
            # Fall back to mean over members that have coverage.
            cov = masks.astype(np.float32)
            denom = cov.sum(axis=0).clip(min=1.0)
            weighted = deltas * cov[..., None]
            agg = (weighted.sum(axis=0) / denom[..., None]).astype(np.float32)
            any_cov = (cov.sum(axis=0) > 0)[..., None]
            agg = np.where(any_cov, agg, 0.0).astype(np.float32)
            out_mask = union_mask
            weights_used = None
        else:
            scores_arr = np.asarray(scores, dtype=np.float32)
            scores_arr = np.maximum(scores_arr, 0.0)
            denom = scores_arr.sum()
            weights = (
                np.full_like(scores_arr, 1.0 / max(K, 1))
                if denom <= 0
                else (scores_arr / denom)
            )
            cov = masks.astype(np.float32)
            wcov = cov * weights[:, None, None]
            wdenom = wcov.sum(axis=0).clip(min=1e-6)
            weighted = deltas * wcov[..., None]
            agg = (weighted.sum(axis=0) / wdenom[..., None]).astype(np.float32)
            any_cov = (cov.sum(axis=0) > 0)[..., None]
            agg = np.where(any_cov, agg, 0.0).astype(np.float32)
            out_mask = union_mask
            weights_used = list(map(float, weights.tolist()))

    if aggregator != "winner_take_all":
        owner_mask = _compute_owner_mask(deltas, agg)

    diagnostics: Dict[str, Any] = {
        "aggregator": aggregator,
        "n_members": int(K),
        "members": [
            {
                "name": m.name,
                "coverage_pixels": int(masks[i].sum()),
                "lpips_score": (None if m.lpips_score is None else float(m.lpips_score)),
            }
            for i, m in enumerate(members)
        ],
        "intersection_pixels": int(intersection_mask.sum()),
        "union_pixels": int(union_mask.sum()),
        "weights": weights_used,
    }
    return AggregatedDelta(
        uv_delta_rgb=agg,
        canonical_target_mask=out_mask,
        owner_mask=owner_mask,
        diagnostics=diagnostics,
    )
