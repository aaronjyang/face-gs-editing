"""Hierarchical-Gaussian-Splatting anchor loss.

The refinement pass optimises only the edit-region Gaussians, but
diffusion-derived gradients leak through to neighbours via the alpha
blend. To keep non-edit Gaussians from drifting, we anchor every
property of every non-edit Gaussian to its pre-edit value with a
per-property weight ``lambda_P``:

    L_anchor = sum_{P in {x, s, q, alpha, c}} lambda_P * || P - P_anchor ||^2_F

Where the anchor values come from a snapshot taken at refinement
start. The defaults match the comprehensive editing upgrade plan
(``xyz: 1e2, scale: 1e1, rot: 1e1, opacity: 1e1, sh: 1e0``); densify
rounds increase ``lambda_xyz`` and ``lambda_scale`` to mimic
generational strengthening (older generations are more constrained).

We also expose a ``L_sh_suppress`` helper that penalises non-zero
higher-order SH on the edit-region Gaussians so the refinement keeps
the "flat patch" appearance we deposit during writeback.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass
class HgsAnchorLossConfig:
    """Per-property anchor weights.

    Each weight is a positive float; zero disables anchoring for that
    property. The weights are multiplied by an additional generation
    multiplier (``per_property_strengthen[P]``) raised to the round
    counter so that older generations get progressively stiffer.
    """

    lambda_xyz: float = 1e2
    lambda_scale: float = 1e1
    lambda_rot: float = 1e1
    lambda_opacity: float = 1e1
    lambda_sh: float = 1.0

    sh_suppress_weight: float = 1.0

    per_property_strengthen: Dict[str, float] = field(
        default_factory=lambda: {
            "xyz": 1.5,
            "scale": 1.5,
            "rot": 1.0,
            "opacity": 1.0,
            "sh": 1.0,
        }
    )


@dataclass
class HgsAnchorSnapshot:
    """Stores the pre-edit values used as the anchor target."""

    means: Any
    scales: Any
    quats: Any
    opacities: Any
    features_dc: Any
    features_rest: Optional[Any]
    edit_mask: Any  # boolean tensor [N], True = edit region


def make_snapshot_from_pipeline(pipeline: Any, edit_mask) -> HgsAnchorSnapshot:
    """Capture the current Gaussian properties as the anchor target."""
    import torch  # noqa: PLC0415

    model = getattr(pipeline, "model", pipeline)
    gp = model.gauss_params
    rest = gp.get("features_rest")
    return HgsAnchorSnapshot(
        means=gp["means"].data.detach().clone(),
        scales=gp["scales"].data.detach().clone(),
        quats=gp["quats"].data.detach().clone(),
        opacities=gp.get("opacities", gp.get("opacity")).data.detach().clone(),
        features_dc=gp["features_dc"].data.detach().clone(),
        features_rest=(rest.data.detach().clone() if rest is not None else None),
        edit_mask=edit_mask.detach().clone() if hasattr(edit_mask, "detach") else torch.as_tensor(edit_mask),
    )


class HgsAnchorLoss:
    """Compute the HGS anchor loss against a snapshot.

    Use as::

        loss_obj = HgsAnchorLoss(config)
        anchor = make_snapshot_from_pipeline(pipeline, edit_mask)
        for round_idx, step in enumerate(...):
            l_anc = loss_obj(pipeline, anchor, generation=round_idx)
            l_sh  = loss_obj.sh_suppress(pipeline, anchor)
            (l_edit + l_anc + l_sh).backward()
    """

    def __init__(self, config: Optional[HgsAnchorLossConfig] = None) -> None:
        self.config = config or HgsAnchorLossConfig()

    def _gen_multiplier(self, prop: str, generation: int) -> float:
        base = self.config.per_property_strengthen.get(prop, 1.0)
        return float(base) ** float(max(0, generation))

    def __call__(
        self,
        pipeline: Any,
        anchor: HgsAnchorSnapshot,
        *,
        generation: int = 0,
    ) -> Any:
        """Return ``L_anchor`` (scalar tensor) for the *non-edit* Gaussians."""
        import torch  # noqa: PLC0415

        model = getattr(pipeline, "model", pipeline)
        gp = model.gauss_params
        keep_mask = ~anchor.edit_mask.to(gp["means"].device)
        if int(keep_mask.sum().item()) == 0:
            return gp["means"].new_zeros(())

        def _diff_sq(name: str, current, baseline) -> Any:
            if current.numel() == 0 or baseline.numel() == 0:
                return gp["means"].new_zeros(())
            current_kept = current[keep_mask]
            if current_kept.numel() == 0:
                return gp["means"].new_zeros(())
            baseline_kept = baseline[keep_mask].to(current_kept.dtype)
            return ((current_kept - baseline_kept) ** 2).mean()

        loss = gp["means"].new_zeros(())
        loss = loss + (
            self.config.lambda_xyz
            * self._gen_multiplier("xyz", generation)
            * _diff_sq("xyz", gp["means"], anchor.means)
        )
        loss = loss + (
            self.config.lambda_scale
            * self._gen_multiplier("scale", generation)
            * _diff_sq("scale", gp["scales"], anchor.scales)
        )
        loss = loss + (
            self.config.lambda_rot
            * self._gen_multiplier("rot", generation)
            * _diff_sq("rot", gp["quats"], anchor.quats)
        )
        op_param = gp.get("opacities", gp.get("opacity"))
        loss = loss + (
            self.config.lambda_opacity
            * self._gen_multiplier("opacity", generation)
            * _diff_sq("opacity", op_param, anchor.opacities)
        )
        loss = loss + (
            self.config.lambda_sh
            * self._gen_multiplier("sh", generation)
            * _diff_sq("sh", gp["features_dc"], anchor.features_dc)
        )
        if (
            anchor.features_rest is not None
            and "features_rest" in gp
            and gp["features_rest"] is not None
            and gp["features_rest"].numel() > 0
        ):
            loss = loss + (
                self.config.lambda_sh
                * self._gen_multiplier("sh", generation)
                * _diff_sq("rest", gp["features_rest"], anchor.features_rest)
            )
        return loss

    def sh_suppress(self, pipeline: Any, anchor: HgsAnchorSnapshot) -> Any:
        """Penalise non-zero higher-order SH on edit-region Gaussians.

        This is a *soft* version of the existing ``zero_higher_sh=True``
        write-back policy: during refinement the edit Gaussians are
        free to learn fine SH if the loss insists, but the SH-suppress
        term keeps them near zero so the deposited "flat patch"
        appearance survives optimisation.
        """
        import torch  # noqa: PLC0415

        model = getattr(pipeline, "model", pipeline)
        gp = model.gauss_params
        rest = gp.get("features_rest")
        if rest is None or rest.numel() == 0 or rest.shape[0] == 0:
            return gp["means"].new_zeros(())
        edit = anchor.edit_mask.to(gp["means"].device)
        if int(edit.sum().item()) == 0:
            return gp["means"].new_zeros(())
        rest_edit = rest[edit]
        if rest_edit.numel() == 0:
            return gp["means"].new_zeros(())
        return self.config.sh_suppress_weight * (rest_edit ** 2).mean()
