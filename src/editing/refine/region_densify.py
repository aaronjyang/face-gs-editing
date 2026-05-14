"""Edit-region-restricted densify/prune for the iterative refiner.

The standard 3D Gaussian Splatting training loop (Kerbl et al., SIGGRAPH
2023) runs a global densification scheduler that splits high-gradient
Gaussians, clones small-scale Gaussians whose gradients are also high,
and prunes low-opacity Gaussians. Running that policy unrestricted
during a single-prompt refinement pass would touch the whole scene; we
only want it on the edit-region Gaussians so non-edit identity stays
put. GaussianEditor (Chen et al., CVPR 2024) calls this idea
"Hierarchical Gaussian Splatting" (HGS) - children inherit a
generation/region tag from their parent so a region-restricted
splitter stays region-restricted across generations.

This module implements a *self-contained* variant of densify/prune
whose membership is gated by an ``edit_mask`` and which operates
directly on the live ``model.gauss_params`` ParameterDict. The host
refiner is expected to:

  1. Build an instance with the initial edit_mask (boolean [N]).
  2. After every backward pass, call ``accumulate_gradients(pipeline)``
     so the densifier can track per-row gradient norms.
  3. At densify boundaries (every ``densify_every`` refiner steps),
     call ``densify_and_prune(pipeline)``. The returned dict carries
     the new edit_mask, the count of additions/removals, and a fresh
     optimiser argument list (since Parameter identities have changed
     after row insertion).

Children inherit the parent's ``edit_mask`` value, so any new Gaussian
spawned from an edit-region parent is itself in the edit region
(matching the GE/HGS child-membership rule).

References (see ``THIRD_PARTY_NOTICES.md``):
- 3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023) - base densify/prune.
- GaussianEditor (Chen et al., CVPR 2024) - hierarchical / region-restricted
  variant we follow.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class RegionDensifyConfig:
    """Tunables for the region-restricted densify/prune scheduler.

    Attributes:
        opacity_threshold: Below this opacity a Gaussian is pruned. We
            default to 5e-3 (the 3DGS reference value).
        max_total_added: Hard cap on the number of newly-introduced
            Gaussians across all densify rounds; protects against
            runaway densification under very loud editor refresh.
        scale_split_threshold: A high-gradient Gaussian is *split*
            (replaced by 2 smaller children) when its largest scale
            exceeds ``scale_split_threshold * scene_extent``; otherwise
            it is *cloned* (duplicated in place). 3DGS uses 0.01 of the
            scene extent.
        scene_extent: Cached scene extent (max diagonal of bbox) used
            for the scale split heuristic. The refiner sets this once
            from the snapshot.
        split_jitter: Multiplier on each parent Gaussian's current scale
            when splitting. This keeps children on the local surface patch;
            using scene extent here would scatter face-edit children far
            away from their parents and make splats visibly noisy.
        residual_threshold: Normalized render residual threshold used for
            split/clone candidate selection. Residuals are supplied by the
            refiner after projecting masked image-space error into canonical
            UV and sampling at edited Gaussian records.
    """

    opacity_threshold: float = 5e-3
    max_total_added: int = 5000
    scale_split_threshold: float = 0.01
    scene_extent: float = 1.0
    split_jitter: float = 0.5
    residual_threshold: float = 0.035


_GAUSS_PARAM_KEYS: Tuple[str, ...] = (
    "means",
    "scales",
    "quats",
    "opacities",
    "opacity",
    "features_dc",
    "features_rest",
)


def _present_keys(gp: Any) -> List[str]:
    """Return the subset of canonical Gaussian param keys present on the model."""
    keys: List[str] = []
    for k in _GAUSS_PARAM_KEYS:
        v = gp.get(k)
        if v is not None and getattr(v, "shape", (0,))[0] > 0:
            keys.append(k)
        elif v is not None and getattr(v, "shape", None) is not None:
            # features_rest can have shape[0] == N even if K=0; include it.
            keys.append(k) if v.shape[0] > 0 else None
    return keys


class RegionDensifyState:
    """Tracks residual stats and grows the parameter tensors."""

    def __init__(
        self,
        pipeline: Any,
        edit_mask,
        config: Optional[RegionDensifyConfig] = None,
        protected_mask=None,
    ) -> None:
        import torch  # noqa: PLC0415

        self.config = config or RegionDensifyConfig()
        model = getattr(pipeline, "model", pipeline)
        gp = model.gauss_params
        n = int(gp["means"].shape[0])
        device = gp["means"].device
        self._device = device
        self._n = n
        self._edit_mask = edit_mask.to(device).clone()
        if protected_mask is None:
            self._protected_mask = torch.zeros(n, dtype=torch.bool, device=device)
        else:
            self._protected_mask = protected_mask.to(device).clone()
            if self._protected_mask.shape[0] != n:
                fixed = torch.zeros(n, dtype=torch.bool, device=device)
                k = min(n, int(self._protected_mask.shape[0]))
                fixed[:k] = self._protected_mask[:k]
                self._protected_mask = fixed
        self._grad_accum = torch.zeros(n, device=device, dtype=torch.float32)
        self._means_grad_accum = torch.zeros(n, device=device, dtype=torch.float32)
        self._residual_accum = torch.zeros(n, device=device, dtype=torch.float32)
        self._residual_count = torch.zeros(n, device=device, dtype=torch.float32)
        self._step_count = 0
        self._total_added = 0

    # ------------------------------------------------------------------
    # Accessors.
    # ------------------------------------------------------------------

    @property
    def edit_mask(self):
        return self._edit_mask

    @property
    def total_added(self) -> int:
        return int(self._total_added)

    @property
    def protected_mask(self):
        return self._protected_mask

    # ------------------------------------------------------------------
    # Stat accumulation.
    # ------------------------------------------------------------------

    def accumulate_gradients(self, pipeline: Any) -> None:
        """Read gradients and update diagnostic per-row accumulators.

        Densification is intentionally residual-driven; gradients are logged
        to explain whether geometry/color parameters received signal.
        """
        import torch  # noqa: PLC0415

        model = getattr(pipeline, "model", pipeline)
        gp = model.gauss_params
        means = gp["means"]
        n = int(means.shape[0])
        device = means.device
        with torch.no_grad():
            saw_grad = means.grad is not None
            if means.grad is not None:
                means_mag = means.grad.detach().abs().sum(dim=-1).float()
            else:
                means_mag = torch.zeros(n, device=device, dtype=torch.float32)
            color_mag = torch.zeros_like(means_mag)
            for key in ("features_dc", "features_rest"):
                param = gp.get(key)
                if param is None or param.grad is None:
                    continue
                saw_grad = True
                g = param.grad.detach().abs().float()
                color_mag = color_mag + g.reshape(g.shape[0], -1).sum(dim=-1)
            if not saw_grad:
                return
            mag = means_mag
            if mag.shape[0] != self._grad_accum.shape[0]:
                # Rows changed (e.g. after a previous densify); resize.
                new_accum = torch.zeros(mag.shape[0], device=mag.device, dtype=torch.float32)
                new_means = torch.zeros_like(new_accum)
                new_residual = torch.zeros_like(new_accum)
                new_residual_count = torch.zeros_like(new_accum)
                # Best-effort: copy whatever overlaps.
                k = min(mag.shape[0], self._grad_accum.shape[0])
                new_accum[:k] = self._grad_accum[:k].to(mag.device)
                new_means[:k] = self._means_grad_accum[:k].to(mag.device)
                new_residual[:k] = self._residual_accum[:k].to(mag.device)
                new_residual_count[:k] = self._residual_count[:k].to(mag.device)
                self._grad_accum = new_accum
                self._means_grad_accum = new_means
                self._residual_accum = new_residual
                self._residual_count = new_residual_count
            self._grad_accum = self._grad_accum + mag
            self._means_grad_accum = self._means_grad_accum + means_mag
            # Reuse _grad_accum for means; expose color separately in diagnostics
            # through the aggregate max returned at densify boundaries.
            self._color_grad_last = color_mag
            self._step_count += 1

    def accumulate_residual_scores(self, residual_scores) -> None:
        """Accumulate per-row normalized residual scores for densification."""
        import torch  # noqa: PLC0415

        scores = torch.as_tensor(
            residual_scores,
            dtype=torch.float32,
            device=self._device,
        )
        if scores.shape[0] != self._residual_accum.shape[0]:
            new_scores = torch.zeros(scores.shape[0], device=self._device, dtype=torch.float32)
            new_counts = torch.zeros_like(new_scores)
            k = min(scores.shape[0], self._residual_accum.shape[0])
            new_scores[:k] = self._residual_accum[:k]
            new_counts[:k] = self._residual_count[:k]
            self._residual_accum = new_scores
            self._residual_count = new_counts
        valid = scores > 0
        self._residual_accum = self._residual_accum + scores
        self._residual_count = self._residual_count + valid.float()

    def reset_accumulators(self) -> None:
        import torch  # noqa: PLC0415

        self._grad_accum = torch.zeros(self._n, device=self._device, dtype=torch.float32)
        self._means_grad_accum = torch.zeros(self._n, device=self._device, dtype=torch.float32)
        self._residual_accum = torch.zeros(self._n, device=self._device, dtype=torch.float32)
        self._residual_count = torch.zeros(self._n, device=self._device, dtype=torch.float32)
        self._step_count = 0

    # ------------------------------------------------------------------
    # Densify / prune.
    # ------------------------------------------------------------------

    def _candidate_split_clone_indices(self, pipeline: Any) -> Tuple[Any, Any, Dict[str, float]]:
        """Return (split_idx, clone_idx) — Long tensors of edit-region rows.

        Split: high residual AND large max-scale.
        Clone: high residual AND small max-scale.
        """
        import torch  # noqa: PLC0415

        model = getattr(pipeline, "model", pipeline)
        gp = model.gauss_params
        device = gp["means"].device
        n = int(gp["means"].shape[0])

        avg_grad = self._grad_accum / max(1, self._step_count)
        avg_means_grad = self._means_grad_accum / max(1, self._step_count)
        residual = self._residual_accum / self._residual_count.clamp_min(1.0)
        big_residual = residual >= float(self.config.residual_threshold)
        edit = self._edit_mask.to(device)
        if edit.shape[0] != n:
            tmp = torch.zeros(n, dtype=torch.bool, device=device)
            k = min(n, edit.shape[0])
            tmp[:k] = edit[:k]
            edit = tmp
            self._edit_mask = edit
        candidates = big_residual & edit

        # Largest-axis scale per Gaussian.
        scales = gp["scales"].detach()
        if scales.dim() != 2:
            scales = scales.view(scales.shape[0], -1)
        # Splatfacto stores log-scales; exponentiate.
        scale_max = torch.exp(scales).max(dim=-1).values
        thr = float(self.config.scale_split_threshold) * float(self.config.scene_extent)

        split_idx = torch.nonzero(candidates & (scale_max > thr), as_tuple=False).squeeze(-1)
        clone_idx = torch.nonzero(candidates & (scale_max <= thr), as_tuple=False).squeeze(-1)
        edit_grad_all = avg_grad[edit] if bool(edit.any().item()) else avg_grad[:0]
        edit_residual_all = residual[edit] if bool(edit.any().item()) else residual[:0]
        color_last = getattr(self, "_color_grad_last", avg_grad.new_zeros(avg_grad.shape))
        diag = {
            "avg_grad_max": float(avg_grad.max().detach().item()) if avg_grad.numel() else 0.0,
            "avg_grad_mean_edit": float(edit_grad_all.mean().detach().item()) if edit_grad_all.numel() else 0.0,
            "avg_means_grad_max": float(avg_means_grad.max().detach().item()) if avg_means_grad.numel() else 0.0,
            "color_grad_max": float(color_last.max().detach().item()) if color_last.numel() else 0.0,
            "avg_residual_max": float(residual.max().detach().item()) if residual.numel() else 0.0,
            "avg_residual_mean_edit": float(edit_residual_all.mean().detach().item()) if edit_residual_all.numel() else 0.0,
            "n_threshold_candidates": int(torch.count_nonzero(candidates).detach().item()),
            "residual_threshold": float(self.config.residual_threshold),
        }
        return split_idx, clone_idx, diag

    def _prune_indices(self, pipeline: Any) -> Any:
        """Return the long tensor of row indices to prune.

        Prune = edit-region AND opacity below threshold.
        """
        import torch  # noqa: PLC0415

        model = getattr(pipeline, "model", pipeline)
        gp = model.gauss_params
        op = gp.get("opacities", gp.get("opacity"))
        if op is None:
            return torch.zeros(0, dtype=torch.long, device=self._device)
        op = op.detach()
        if op.dim() == 2 and op.shape[1] == 1:
            op = op.squeeze(-1)
        # Splatfacto stores logit-opacity; sigmoid back to [0, 1].
        op_visible = torch.sigmoid(op)
        thr = float(self.config.opacity_threshold)
        edit = self._edit_mask.to(op.device)
        if edit.shape[0] != op.shape[0]:
            tmp = torch.zeros(op.shape[0], dtype=torch.bool, device=op.device)
            k = min(op.shape[0], edit.shape[0])
            tmp[:k] = edit[:k]
            edit = tmp
        protected = self._protected_mask.to(op.device)
        if protected.shape[0] != op.shape[0]:
            tmp = torch.zeros(op.shape[0], dtype=torch.bool, device=op.device)
            k = min(op.shape[0], protected.shape[0])
            tmp[:k] = protected[:k]
            protected = tmp
            self._protected_mask = protected
        prune = (op_visible < thr) & edit & (~protected)
        return torch.nonzero(prune, as_tuple=False).squeeze(-1)

    def _grow_param(self, gp: Any, key: str, new_rows: Any) -> None:
        import torch  # noqa: PLC0415
        from torch import nn  # noqa: PLC0415

        param = gp.get(key)
        if param is None:
            return
        if new_rows.shape[0] == 0:
            return
        if new_rows.dtype != param.dtype:
            new_rows = new_rows.to(param.dtype)
        if new_rows.device != param.device:
            new_rows = new_rows.to(param.device)
        cat = torch.cat([param.data, new_rows], dim=0)
        new_param = nn.Parameter(cat, requires_grad=param.requires_grad)
        gp[key] = new_param

    def _shrink_param(self, gp: Any, key: str, keep_mask: Any) -> None:
        import torch  # noqa: PLC0415
        from torch import nn  # noqa: PLC0415

        param = gp.get(key)
        if param is None:
            return
        kept = param.data[keep_mask.to(param.device)]
        new_param = nn.Parameter(kept, requires_grad=param.requires_grad)
        gp[key] = new_param

    def densify_and_prune(self, pipeline: Any) -> Dict[str, Any]:
        """Run one round of region-restricted split/clone + prune.

        Returns a diagnostic dict with the counts of operations
        applied. After this call the host refiner MUST rebuild its
        optimiser because Parameter identities for the grown keys
        have changed.
        """
        import torch  # noqa: PLC0415

        model = getattr(pipeline, "model", pipeline)
        gp = model.gauss_params
        device = gp["means"].device

        split_idx, clone_idx, grad_diag = self._candidate_split_clone_indices(pipeline)
        # Cap total additions across all rounds.
        budget = max(0, int(self.config.max_total_added) - self._total_added)
        n_split_planned = int(split_idx.numel())
        n_clone_planned = int(clone_idx.numel())
        n_new_planned = 2 * n_split_planned + n_clone_planned
        if n_new_planned > budget:
            # Prefer to keep all clones (cheapest, no jitter), drop excess splits.
            allowed_split_pairs = max(0, (budget - n_clone_planned) // 2)
            split_idx = split_idx[:allowed_split_pairs]

        diag: Dict[str, Any] = {
            "n_split": int(split_idx.numel()),
            "n_clone": int(clone_idx.numel()),
            "n_added": 0,
            "n_pruned": 0,
            "budget_remaining_before": budget,
            **grad_diag,
        }

        keys = _present_keys(gp)

        if split_idx.numel() > 0 or clone_idx.numel() > 0:
            new_rows_per_key: Dict[str, List[Any]] = {k: [] for k in keys}

            if split_idx.numel() > 0:
                with torch.no_grad():
                    means = gp["means"].data[split_idx]
                    parent_scales = torch.exp(gp["scales"].data[split_idx]).to(means.device)
                    jitter_std = parent_scales * float(self.config.split_jitter)
                    jitter = torch.randn(
                        (split_idx.shape[0], 3), device=device, dtype=means.dtype
                    ) * jitter_std.to(dtype=means.dtype)
                    child_a = means + jitter
                    child_b = means - jitter
                    new_rows_per_key["means"].append(child_a)
                    new_rows_per_key["means"].append(child_b)
                    for k in keys:
                        if k == "means":
                            continue
                        if k == "scales":
                            shrink = (gp["scales"].data[split_idx] - float(np.log(1.6))).to(device)
                            new_rows_per_key[k].append(shrink)
                            new_rows_per_key[k].append(shrink.clone())
                        else:
                            block = gp[k].data[split_idx].clone()
                            new_rows_per_key[k].append(block)
                            new_rows_per_key[k].append(block.clone())

            if clone_idx.numel() > 0:
                with torch.no_grad():
                    for k in keys:
                        new_rows_per_key[k].append(gp[k].data[clone_idx].clone())

            # Concatenate per-key new rows and grow the parameters.
            for k in keys:
                if not new_rows_per_key[k]:
                    continue
                rows = torch.cat(new_rows_per_key[k], dim=0)
                self._grow_param(gp, k, rows)

            # Update bookkeeping.
            n_added = 2 * int(split_idx.numel()) + int(clone_idx.numel())
            diag["n_added"] = n_added
            self._total_added += n_added

            # Children inherit edit_mask=True.
            new_mask_rows = torch.ones(n_added, dtype=torch.bool, device=device)
            self._edit_mask = torch.cat([self._edit_mask.to(device), new_mask_rows], dim=0)
            new_protected_rows = torch.zeros(n_added, dtype=torch.bool, device=device)
            self._protected_mask = torch.cat(
                [self._protected_mask.to(device), new_protected_rows],
                dim=0,
            )
            # Resize gradient accumulator with zeros for new rows.
            new_accum = torch.zeros(
                self._edit_mask.shape[0], device=device, dtype=torch.float32
            )
            new_means = torch.zeros_like(new_accum)
            new_residual = torch.zeros_like(new_accum)
            new_residual_count = torch.zeros_like(new_accum)
            new_accum[: self._grad_accum.shape[0]] = self._grad_accum
            new_means[: self._means_grad_accum.shape[0]] = self._means_grad_accum
            new_residual[: self._residual_accum.shape[0]] = self._residual_accum
            new_residual_count[: self._residual_count.shape[0]] = self._residual_count
            self._grad_accum = new_accum
            self._means_grad_accum = new_means
            self._residual_accum = new_residual
            self._residual_count = new_residual_count
            self._n = self._edit_mask.shape[0]

        # Prune low-opacity edit-region rows AFTER additions so the new
        # rows get a chance to optimise before the next prune sees them.
        prune_idx = self._prune_indices(pipeline)
        if prune_idx.numel() > 0:
            keep_mask = torch.ones(int(gp["means"].shape[0]), dtype=torch.bool, device=device)
            keep_mask[prune_idx] = False
            for k in keys:
                self._shrink_param(gp, k, keep_mask)
            self._edit_mask = self._edit_mask.to(device)[keep_mask]
            self._protected_mask = self._protected_mask.to(device)[keep_mask]
            self._grad_accum = self._grad_accum[keep_mask]
            self._means_grad_accum = self._means_grad_accum[keep_mask]
            self._residual_accum = self._residual_accum[keep_mask]
            self._residual_count = self._residual_count[keep_mask]
            self._n = int(self._edit_mask.shape[0])
            diag["n_pruned"] = int(prune_idx.numel())

        # Reset accumulators so the next window starts clean.
        self.reset_accumulators()
        diag["total_added_so_far"] = int(self._total_added)
        diag["n_gaussians_after"] = int(gp["means"].shape[0])
        diag["n_protected"] = int(torch.count_nonzero(self._protected_mask).detach().item())
        return diag


def estimate_scene_extent(pipeline: Any) -> float:
    """Cheap scene-extent proxy: 0.5 * max diag of the means bbox."""
    import torch  # noqa: PLC0415

    model = getattr(pipeline, "model", pipeline)
    gp = model.gauss_params
    means = gp["means"].detach()
    bbox_min = means.min(dim=0).values
    bbox_max = means.max(dim=0).values
    diag = float((bbox_max - bbox_min).norm().item())
    return 0.5 * diag if diag > 0 else 1.0
