"""Editor-ensemble anchor-view backend (Tier 3a).

Runs each backend listed in ``EditSpec.ensemble_members`` on the same
edit spec, then combines their canonical UV deltas with the strategy
in ``EditSpec.ensemble_aggregator``. The production-safe default is
``winner_take_all``: choose exactly one backend per texel.
The aggregated result is exposed as a single :class:`BackendResult` so
the existing pipeline orchestrator can do its UV deposition + writeback
unchanged.

Trade-off and rationale: a single backend can fail silently for a given
prompt (e.g. CN-NormalBAE bleeds, CN-Inpaint-SD15 desaturates, IP2P
distorts geometry). The ensemble swaps "depend on the strongest single
backend" for "choose the strongest backend per texel" at the cost of
running K diffusion passes per anchor instead of one. Median/mean modes
remain available for diagnostics, but they are not the recommended path
because they can soften facial detail.

Recursion is forbidden: the EditSpec validator rejects ``ensemble_view_*``
or ``anchor_view_ensemble`` as a member of an ensemble.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.editing.backends._uv_delta_aggregator import (
    AggregatedDelta,
    EnsembleMember,
    aggregate_uv_deltas,
)
from src.editing.backends.editor_backends import (
    BackendResult,
    _register,
    dispatch_editor,
)
from src.editing.edit_spec import EditSpec


def _spec_for_member(spec: EditSpec, member_mode: str) -> EditSpec:
    """Return a frozen copy of ``spec`` whose ``editor_mode`` is overridden.

    Backends consume the same EditSpec fields, so member dispatches see
    the same prompt / region / mask stack / refiner knobs as the
    parent. We only override ``editor_mode``; ``ensemble_members`` and
    ``ensemble_aggregator`` are left in place because the member
    backend ignores them.
    """
    return replace(spec, editor_mode=member_mode)


def _try_lpips_member_score(
    member_name: str,
    member_result: BackendResult,
) -> Optional[float]:
    """Estimate per-member edit-signal strength via UV-delta magnitude.

    A full LPIPS-on-render score would require keeping each member's
    rendered/edited anchor pair around, which is more invasive than we
    want at this layer. As a first approximation we use the L2 norm of
    the masked UV delta - a backend that wrote a strong, large delta in
    the target region inherits a higher weight. This is a defensible
    proxy because the canonical UV space is a surface chart, so delta
    magnitude correlates monotonically with the per-Gaussian color
    change the backend would deposit.
    """
    delta = member_result.uv_delta_rgb
    mask = member_result.canonical_target_mask
    if delta is None or mask is None:
        return None
    masked = delta * mask[..., None].astype(delta.dtype)
    n_pix = int(mask.sum())
    if n_pix == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(masked.astype(np.float32) ** 2)))
    return rms


def anchor_view_ensemble(
    spec: EditSpec, canonical: Dict[str, Any], pipeline: Any
) -> BackendResult:
    """Run each ``spec.ensemble_members`` backend and aggregate the UV deltas."""
    if spec.editor_mode != "anchor_view_ensemble":
        raise ValueError(
            f"anchor_view_ensemble called with editor_mode={spec.editor_mode!r}; "
            "expected 'anchor_view_ensemble'."
        )
    members = spec.ensemble_members
    if not members or len(members) < 2:
        raise ValueError(
            "anchor_view_ensemble requires EditSpec.ensemble_members to list "
            "at least 2 backends."
        )

    member_results: List[Tuple[str, BackendResult]] = []
    for member_mode in members:
        if member_mode == "anchor_view_ensemble":
            raise ValueError(
                "anchor_view_ensemble cannot recurse: a member is itself the ensemble."
            )
        member_spec = _spec_for_member(spec, member_mode)
        backend_fn = dispatch_editor(member_mode)
        print(
            f"[ensemble] dispatching member backend: {member_mode!r}",
            flush=True,
        )
        result = backend_fn(member_spec, canonical, pipeline)
        member_results.append((member_mode, result))

    members_for_agg: List[EnsembleMember] = []
    for name, result in member_results:
        score: Optional[float] = None
        if spec.ensemble_aggregator in {"lpips_weighted", "winner_take_all"}:
            score = _try_lpips_member_score(name, result)
        members_for_agg.append(
            EnsembleMember(
                name=name,
                uv_delta_rgb=np.asarray(result.uv_delta_rgb, dtype=np.float32),
                canonical_target_mask=np.asarray(
                    result.canonical_target_mask, dtype=bool
                ),
                lpips_score=score,
            )
        )

    aggregated: AggregatedDelta = aggregate_uv_deltas(
        members=members_for_agg, aggregator=spec.ensemble_aggregator
    )

    diagnostics: Dict[str, Any] = {
        "aggregator": spec.ensemble_aggregator,
        "members": list(members),
        "aggregator_diag": aggregated.diagnostics,
        "per_member_diagnostics": [
            {"name": name, "diagnostics": r.diagnostics}
            for name, r in member_results
        ],
    }
    return BackendResult(
        uv_delta_rgb=aggregated.uv_delta_rgb,
        canonical_target_mask=aggregated.canonical_target_mask,
        owner_mask=aggregated.owner_mask,
        diagnostics=diagnostics,
    )


_register("anchor_view_ensemble", anchor_view_ensemble)
