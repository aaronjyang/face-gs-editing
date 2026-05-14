"""Editor backend registry for the canonical UV pipeline.

Each backend is a pure function with the signature::

    backend(spec: EditSpec, canonical: Dict, pipeline: Any, *, workdir: Path)
        -> BackendResult

The pipeline orchestrator at :mod:`src.editing.runtime.pipeline` looks
the chosen ``spec.editor_mode`` up in :data:`_BACKEND_REGISTRY` and calls
the resulting function. The backend is responsible for everything from
"render anchor view" through "produce a UV-space delta" - i.e. it owns
the entire view-to-UV path.

The orchestrator does the writeback (sample UV delta to per-Gaussian
records, call ``apply_appearance_edits``) and the validation rendering
so all backends share a single, well-tested writeback codepath.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

from src.editing.edit_spec import EditSpec, VALID_EDITOR_MODES


@dataclass
class BackendResult:
    """What every backend returns.

    Attributes:
        uv_delta_rgb: ``[Hu, Wu, 3]`` float32 in [-255, 255]. Texels with
            no edit are 0. The orchestrator adds this to the original
            canvas, samples per-Gaussian RGB, and writes the result back
            to ``features_dc``.
        uv_target_rgb: optional ``[Hu, Wu, 3]`` uint8/float RGB canvas that
            already represents the backend's desired absolute color on the
            covered texels. When present, the orchestrator uses it instead of
            reconstructing ``base_canvas + uv_delta`` for writeback on those
            texels. This preserves model-produced local texture/color changes
            that should not be re-mixed with the original canonical atlas.
        canonical_target_mask: ``[Hu, Wu]`` bool. The hard binary mask
            from the canonical bundle, AND'd with whatever coverage the
            backend actually achieved. Texels outside this mask are
            untouched in the writeback (Phase E: this is the only post-
            backend gate).
        owner_mask: ``[Hu, Wu]`` int (or None). For multi-anchor
            backends, records the index of the anchor that "owned"
            (first wrote to) each texel. Used for diagnostics only.
        diagnostics: free-form dict written into ``stats.json`` next to
            the run output. Backends should record per-anchor metrics
            here (delta magnitude, hit ratio, mode strings, etc.).
        makeup_atlas: optional decomposed UV atlas used by the higher-quality
            reprojection path. The runtime persists it as diagnostics and can
            later promote it into learnable refiner supervision.
    """

    uv_delta_rgb: np.ndarray
    canonical_target_mask: np.ndarray
    uv_target_rgb: Optional[np.ndarray] = None
    owner_mask: Optional[np.ndarray] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    makeup_atlas: Optional[Dict[str, Any]] = None


BackendFn = Callable[[EditSpec, Dict[str, Any], Any], BackendResult]


_BACKEND_REGISTRY: Dict[str, BackendFn] = {}


def _register(name: str, fn: BackendFn) -> None:
    if name not in VALID_EDITOR_MODES:
        raise ValueError(
            f"register: backend {name!r} is not in EditSpec.VALID_EDITOR_MODES."
        )
    _BACKEND_REGISTRY[name] = fn


def dispatch_editor(name: str) -> BackendFn:
    """Return the backend function registered under ``name``.

    Raises ``KeyError`` if ``name`` is unknown. Backends are imported
    lazily so importing this module does not pull in diffusers/torch.
    """
    if name not in _BACKEND_REGISTRY:
        _ensure_backends_imported()
    if name not in _BACKEND_REGISTRY:
        raise KeyError(
            f"editor_mode {name!r} is not registered. "
            f"Valid modes: {sorted(_BACKEND_REGISTRY.keys())}"
        )
    return _BACKEND_REGISTRY[name]


def _ensure_backends_imported() -> None:
    """Import every concrete backend module so they self-register.

    Done lazily inside :func:`dispatch_editor` to keep CPU-only callers
    (tests, dataset tools) free from the heavy diffusers/torch import
    cost until they actually need to dispatch an editor.
    """
    from src.editing.backends import (  # noqa: F401
        gaussian_paint_validator,
        uv_paint_validator,
        uv_canvas_paint,
        ip2p_single_view,
        anchor_view_ip2p,
        anchor_view_sdxl_ip2p,
        anchor_view_brushedit,
        anchor_view_flux_kontext,
        anchor_view_diffusion,
        anchor_view_controlnet_normalbae,
        anchor_view_controlnet_depth_sd15,
        anchor_view_controlnet_depth_sdxl,
        anchor_view_controlnet_pp_depth,
        anchor_view_img2img,
        anchor_view_controlnet_normalbae_img2img,
        anchor_view_controlnet_depth_sd15_img2img,
        anchor_view_controlnet_depth_sdxl_img2img,
        anchor_view_controlnet_pp_depth_img2img,
        # GaussianEditor-style ControlNet variants (replace 03-06 in the
        # comparison grid; the legacy four backends remain importable
        # for backwards compatibility but are not used in default runs).
        anchor_view_controlnet_ip2p,
        anchor_view_controlnet_inpaint_sd15,
        # Tier 3: editor-ensemble dispatcher.
        anchor_view_ensemble,
    )


def _identity_workdir(canonical: Dict[str, Any]) -> Path:
    """Helper for backends that want a place to dump intermediate PNGs.

    Pipeline passes its own workdir explicitly; this is a fallback used
    only by ad-hoc unit tests that wire backends directly.
    """
    out = Path("./_backend_workdir")
    out.mkdir(parents=True, exist_ok=True)
    return out
