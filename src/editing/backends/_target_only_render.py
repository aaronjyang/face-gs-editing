"""Target-only rendering helper (GaussianEditor "render only target" trick).

When the diffusion model is asked to edit lips inside a full-face render,
the un-targeted pixels (skin, hair, background) eat the model's capacity
and pull the edit toward "blend seamlessly with surrounding skin". The
fix is to render the scene **twice**:

    view_full         - normal anchor render, the source of the eventual
                        view delta and the canonical writeback target.
    view_target_only  - same camera, but every Gaussian outside the edit
                        region has its opacity zeroed so only target
                        Gaussians produce light. The diffusion model
                        sees the lips/iris/etc filling the frame on a
                        neutral (alpha=0) background.

After diffusion edits ``view_target_only`` to ``edited_target_only``, the
delta is composited back into ``view_full`` through the projected target
mask before back-projection to UV proceeds.

This module owns three responsibilities:

1. Pick which Gaussians belong to the target. The selection uses:
     * canonical region membership  (record.region_membership)
     * UV mask sampling at the Gaussian's canonical_uv (final canonical mask)
   Anything that is true under either of these is a target Gaussian.

2. Snapshot/restore opacity. We touch only ``model.gauss_params['opacities']``
   (or the pre-sigmoid ``opacity_logits``); ``features_dc`` is left alone
   so depth/normal renders keep their ordering. For non-target Gaussians
   we set the pre-sigmoid value far negative (sigmoid -> 0).

3. Composite the delta. Given an edited target-only RGB and the original
   target-only render, ``compose_delta`` returns a full-frame view delta
   gated by the projected target mask, ready to feed the existing
   ``project_view_delta_to_uv``.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np


_SOFT_NEG_INF = -1e3
"""Pre-sigmoid value used to zero a Gaussian's opacity.

Setting ``opacity_logit = -1000`` drives the sigmoid to ~0 in float16
without underflowing to NaN. The original logits are restored from the
snapshot afterwards.
"""


def _get_model(pipeline: Any) -> Any:
    return getattr(pipeline, "model", pipeline)


def _opacity_param(model: Any):
    gp = getattr(model, "gauss_params", None)
    # ``gauss_params`` is a ``torch.nn.ParameterDict`` in Splatfacto, which
    # is *not* an instance of ``dict`` but quacks like one.
    if gp is None or not (hasattr(gp, "__contains__") and hasattr(gp, "__getitem__")):
        raise RuntimeError("Model does not expose a gauss_params mapping.")
    for key in ("opacities", "opacity", "alphas"):
        if key in gp:
            return gp[key]
    raise RuntimeError(
        "Model gauss_params has no opacity-like key (looked for "
        "'opacities', 'opacity', 'alphas')."
    )


def select_target_gaussian_ids(
    *,
    canonical: Dict[str, Any],
    final_canonical_mask: np.ndarray,
    region_name: str,
    region_membership_floor: float = 0.05,
) -> List[int]:
    """Return the list of Gaussian IDs that belong to the edit target.

    A Gaussian counts as a target if any of:
      * its canonical_uv lands inside ``final_canonical_mask``,
      * ``record.region_membership[region_name]`` >= floor.

    The first criterion is the strongest because it follows the same
    rule the writeback uses; the others are belt-and-suspenders for
    Gaussians whose canonical_uv is missing or marginal.
    """
    records = canonical.get("records") or []
    h, w = final_canonical_mask.shape
    target_ids: List[int] = []
    for record in records:
        gid = int(record.gaussian_id)
        is_target = False
        cu = getattr(record, "canonical_uv", None)
        if cu is not None and getattr(record, "canonical_visible", False):
            u_int = int(round(float(cu[0])))
            v_int = int(round(float(cu[1])))
            if 0 <= u_int < w and 0 <= v_int < h and final_canonical_mask[v_int, u_int] > 0:
                is_target = True
        if not is_target:
            membership = float(getattr(record, "region_membership", {}).get(region_name, 0.0))
            if membership >= float(region_membership_floor):
                is_target = True
        if is_target:
            target_ids.append(gid)
    return target_ids


@contextmanager
def temporarily_isolate_targets(
    pipeline: Any,
    target_gaussian_ids: Sequence[int],
) -> Iterator[None]:
    """Context manager that zeroes out non-target Gaussian opacities.

    On exit (whether by normal completion or exception) the original
    opacity logits are restored byte-for-byte from a snapshot.
    """
    import torch

    model = _get_model(pipeline)
    op_param = _opacity_param(model)
    snapshot = op_param.data.detach().clone()
    n_total = op_param.shape[0]
    target_set = set(int(v) for v in target_gaussian_ids)
    if not target_set:
        # No targets: yield without changing anything (the "target-only"
        # render then equals the empty scene; caller decides what to do).
        try:
            yield
        finally:
            return
    keep_mask = torch.zeros(n_total, dtype=torch.bool, device=op_param.device)
    indices = torch.tensor(sorted(target_set), dtype=torch.long, device=op_param.device)
    keep_mask[indices] = True
    new_value = snapshot.clone()
    # ``opacities`` is typically pre-sigmoid logits in Splatfacto, but
    # some forks store sigmoid'd values directly. We support both by
    # detecting the value range.
    is_logit = bool(snapshot.min().item() < 0.0 or snapshot.max().item() > 1.0001)
    if is_logit:
        new_value[~keep_mask] = _SOFT_NEG_INF
    else:
        new_value[~keep_mask] = 0.0
    try:
        op_param.data.copy_(new_value)
        yield
    finally:
        op_param.data.copy_(snapshot)


def render_full_and_target_only(
    *,
    pipeline: Any,
    camera: Any,
    target_gaussian_ids: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Render ``view_full`` and ``view_target_only`` from the same camera.

    Returns ``(view_full_rgb_u8, view_target_only_rgb_u8)``. Both are
    ``[H, W, 3]`` uint8 arrays. The opacity bypass is reverted before
    this function returns regardless of outcome.
    """
    from src.face.edit_runner_utils import render_rgb_uint8  # noqa: PLC0415

    view_full = render_rgb_uint8(pipeline, camera)
    with temporarily_isolate_targets(pipeline, target_gaussian_ids):
        view_target_only = render_rgb_uint8(pipeline, camera)
    return view_full, view_target_only


def compose_delta(
    *,
    view_full: np.ndarray,
    view_target_only: np.ndarray,
    edited_target_only: np.ndarray,
    target_mask01: np.ndarray,
) -> np.ndarray:
    """Return ``[H, W, 3]`` float32 view delta in [-255, 255].

    The delta is computed as ``edited_target_only - view_target_only``
    (so the target region carries the model's actual color change),
    then masked by ``target_mask01`` so it never affects non-target
    pixels in the eventual UV back-projection.

    We deliberately do **not** subtract ``view_full``: comparing edited
    to target-only keeps the surrounding skin out of the delta, which is
    the whole point of the target-only render trick.
    """
    if edited_target_only.shape != view_target_only.shape:
        raise ValueError(
            f"edited_target_only shape {edited_target_only.shape} != "
            f"view_target_only {view_target_only.shape}."
        )
    if target_mask01.shape != view_target_only.shape[:2]:
        raise ValueError(
            f"target_mask01 shape {target_mask01.shape} does not match "
            f"view {view_target_only.shape[:2]}."
        )
    delta = edited_target_only.astype(np.float32) - view_target_only.astype(np.float32)
    mask = (target_mask01 > 0.5)[..., None].astype(np.float32)
    return delta * mask
