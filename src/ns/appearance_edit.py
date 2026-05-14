"""Write-back layer for editing Splatfacto Gaussian appearance.

Maps edited canonical RGB colors onto the live model parameters without
touching geometry or permanently overwriting the checkpoint.

The DC term of the spherical-harmonic appearance (``features_dc``) is the
view-independent base color of each Gaussian in the 3DGS formulation
(Kerbl et al., 2023). The constant ``C0 = 1 / (2 * sqrt(pi))`` is the
zeroth-order real spherical-harmonic basis value, which is why the
RGB <-> features_dc conversion below subtracts/adds 0.5 and divides/multiplies
by ``C0``: it maps RGB in [0, 1] through the (centred) SH DC channel that
3DGS rasterizers expect. Higher-order SH bands (``features_rest``) are
suppressed in :func:`src.editing.runtime.gaussian_writeback` for paint-style
edits so the edited color stays view-stable across the anchor cameras.

References (see ``THIRD_PARTY_NOTICES.md``):
- 3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023) - SH appearance model.
- Nerfstudio / splatfacto (Tancik et al., SIGGRAPH 2023) - parameter layout.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

C0 = 0.28209479177387814


def _get_model(pipeline: Any) -> Any:
    return getattr(pipeline, "model", pipeline)


def _sh_degree(model: Any) -> int:
    config = getattr(model, "config", None)
    if config is not None:
        deg = getattr(config, "sh_degree", None)
        if deg is not None:
            return int(deg)
    return 3


def rgb_to_features_dc(rgb: torch.Tensor, sh_degree: int) -> torch.Tensor:
    """Convert linear RGB in [0,1] to the features_dc representation.

    Args:
        rgb: shape ``[..., 3]``, values in [0, 1].
        sh_degree: from model config; controls encoding branch.
    """
    if sh_degree > 0:
        return (rgb - 0.5) / C0
    return torch.logit(rgb.clamp(1e-6, 1 - 1e-6))


def features_dc_to_rgb(features_dc: torch.Tensor, sh_degree: int) -> torch.Tensor:
    """Inverse of :func:`rgb_to_features_dc`."""
    if sh_degree > 0:
        return features_dc * C0 + 0.5
    return torch.sigmoid(features_dc)


@dataclass
class AppearanceSnapshot:
    """Stores a copy of the baseline appearance tensors for safe rollback."""
    features_dc: torch.Tensor
    features_rest: Optional[torch.Tensor]


def snapshot_appearance(pipeline: Any) -> AppearanceSnapshot:
    """Deep-copy the current appearance parameters so edits are reversible."""
    model = _get_model(pipeline)
    dc = model.gauss_params["features_dc"].data.clone()
    rest_param = model.gauss_params.get("features_rest")
    rest = rest_param.data.clone() if rest_param is not None else None
    return AppearanceSnapshot(features_dc=dc, features_rest=rest)


def restore_appearance(pipeline: Any, snapshot: AppearanceSnapshot) -> None:
    """Restore baseline appearance from a previously taken snapshot."""
    model = _get_model(pipeline)
    model.gauss_params["features_dc"].data.copy_(snapshot.features_dc)
    if snapshot.features_rest is not None:
        rest_param = model.gauss_params.get("features_rest")
        if rest_param is not None:
            rest_param.data.copy_(snapshot.features_rest)


def persist_appearance_edits(
    pipeline: Any,
    out_path: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Save the currently active appearance tensors for later reuse.

    Writes ``features_dc`` (and ``features_rest`` when present) as a
    ``torch.save`` bundle alongside a small JSON sidecar with metadata such
    as the edit instruction, resolved spec, and edited-Gaussian counts.
    Geometry/opacity/scale are not touched; callers can therefore restore
    the baseline model and drop this bundle into it to recover the edit.
    """
    model = _get_model(pipeline)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    features_dc = model.gauss_params["features_dc"].data.detach().cpu().clone()
    payload: Dict[str, torch.Tensor] = {"features_dc": features_dc}
    rest_param = model.gauss_params.get("features_rest")
    if rest_param is not None:
        payload["features_rest"] = rest_param.data.detach().cpu().clone()
    torch.save(payload, out_path)

    sidecar_path = out_path.with_suffix(out_path.suffix + ".json")
    sidecar = {
        "tensor_path": out_path.name,
        "num_gaussians": int(features_dc.shape[0]),
        "sh_degree": _sh_degree(model),
        "has_features_rest": bool(rest_param is not None),
    }
    if metadata:
        sidecar["metadata"] = metadata
    sidecar_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "tensor_path": str(out_path),
        "sidecar_path": str(sidecar_path),
        "num_gaussians": int(features_dc.shape[0]),
        "has_features_rest": bool(rest_param is not None),
    }


def apply_persisted_edits(pipeline: Any, tensor_path: Path) -> Dict[str, Any]:
    """Load a saved appearance bundle and write it into ``pipeline``."""
    model = _get_model(pipeline)
    bundle = torch.load(Path(tensor_path), map_location="cpu", weights_only=True)
    dc = bundle["features_dc"]
    dc_param = model.gauss_params["features_dc"]
    model.gauss_params["features_dc"].data.copy_(dc.to(device=dc_param.device, dtype=dc_param.dtype))
    restored_rest = False
    if "features_rest" in bundle:
        rest_param = model.gauss_params.get("features_rest")
        if rest_param is not None:
            rest = bundle["features_rest"]
            rest_param.data.copy_(rest.to(device=rest_param.device, dtype=rest_param.dtype))
            restored_rest = True
    return {
        "tensor_path": str(tensor_path),
        "num_gaussians": int(dc.shape[0]),
        "restored_features_rest": restored_rest,
    }


def apply_appearance_edits(
    pipeline: Any,
    edited_gaussian_ids: Sequence[int],
    edited_rgb_values: Sequence[Sequence[float]],
    *,
    zero_higher_sh: bool = True,
    higher_sh_scale: float = 1.0,
) -> Dict[str, Any]:
    """Write edited RGB colors into the live model's appearance parameters.

    Args:
        pipeline: loaded Nerfstudio pipeline.
        edited_gaussian_ids: row indices into the Gaussian parameter arrays.
        edited_rgb_values: per-Gaussian target RGB in [0, 255] (matching
            canonical edit convention).
        zero_higher_sh: if True (default), the higher-order spherical
            harmonics (``features_rest``) of edited Gaussians are zeroed
            so the edited color renders as a flat Lambertian patch instead
            of inheriting the pre-edit view-dependent shading. This is the
            recommended setting for the canonical UV deposition pipeline
            because the original SH was learned for the original color and
            a different color is now being deposited; keeping the old SH
            produces the "waxy view-dependent halo" failure mode.
        higher_sh_scale: only consulted when ``zero_higher_sh=False``.
            Multiplicative damping factor (in [0, 1]) applied to
            ``features_rest`` for edited Gaussians.

    Returns:
        dict with metadata about the write-back (counts, sh_degree used, etc.).
    """
    model = _get_model(pipeline)
    sh_deg = _sh_degree(model)
    device = model.gauss_params["features_dc"].device
    dtype = model.gauss_params["features_dc"].dtype
    if zero_higher_sh:
        higher_sh_scale = 0.0
    else:
        higher_sh_scale = float(np.clip(float(higher_sh_scale), 0.0, 1.0))

    ids = list(edited_gaussian_ids)
    rgb_list = list(edited_rgb_values)
    if len(ids) != len(rgb_list):
        raise ValueError(
            f"Mismatch: {len(ids)} Gaussian IDs but {len(rgb_list)} RGB values."
        )
    if not ids:
        return {
            "num_edited": 0,
            "sh_degree": sh_deg,
            "higher_sh_scale": higher_sh_scale,
            "zero_higher_sh": higher_sh_scale == 0.0,
            "features_rest_scaled": 0,
            "features_rest_zeroed": 0,
        }

    rgb_tensor = torch.tensor(rgb_list, dtype=dtype, device=device) / 255.0
    rgb_tensor = rgb_tensor.clamp(0.0, 1.0)
    dc_values = rgb_to_features_dc(rgb_tensor, sh_deg)

    idx_tensor = torch.tensor(ids, dtype=torch.long, device=device)
    model.gauss_params["features_dc"].data[idx_tensor] = dc_values

    rest_scaled = 0
    rest_zeroed = 0
    if higher_sh_scale < 1.0:
        rest_param = model.gauss_params.get("features_rest")
        if rest_param is not None and rest_param.shape[0] > 0:
            model.gauss_params["features_rest"].data[idx_tensor] = (
                model.gauss_params["features_rest"].data[idx_tensor] * higher_sh_scale
            )
            rest_scaled = len(ids)
            if higher_sh_scale == 0.0:
                rest_zeroed = len(ids)

    return {
        "num_edited": len(ids),
        "sh_degree": sh_deg,
        "higher_sh_scale": higher_sh_scale,
        "zero_higher_sh": higher_sh_scale == 0.0,
        "features_rest_scaled": rest_scaled,
        "features_rest_zeroed": rest_zeroed,
    }
