"""Region-name resolution for canonical hard masks.

Atomic regions like ``"face"``, ``"lips"``, ``"nose"``, ``"brows"`` map 1:1
into ``canonical["editability_hard"][<region>]`` because
:func:`src.face.editability.build_editability_bundle` builds one hard mask per
entry of ``REGION_NAMES``. Those per-region masks follow the FLAME UV
partitioning (Li et al., 2017): ``editability_hard["face"]`` is the FLAME
face-skin part with the lips, brows, eyes and inner-mouth carved out, so a
"face" edit cannot leak onto adjacent structures it does not own.

That partitioning is exactly wrong for whole-face cosmetic edits (clown
paint, full-face tattoo, foundation makeup): those edits *must* deposit
onto lips, brow ridge, and nose tip, but the per-region carve-out leaves
the writeback mask with explicit holes there.

This module introduces the composite region ``"face_inclusive"`` whose hard
mask is the boolean union of ``face | lips | nose | brows``. It is composed
at runtime from the existing per-region hard masks, so canonical bundles do
not need to be rebuilt. Backends and the runtime mask stack call
:func:`resolve_region_hard_mask` instead of indexing ``editability_hard``
directly, which keeps the behaviour for atomic regions identical and only
materialises the union when explicitly requested.

References (see ``THIRD_PARTY_NOTICES.md``):
- FLAME (Li et al., SIGGRAPH Asia 2017) - source of the per-region UV
  partitioning we rebuild against.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np


INCLUSIVE_FACE_REGION = "face_inclusive"

# Components of ``face_inclusive``. ``"brows"`` is the bilateral brow region
# (already a union of left/right brows in the editability bundle), so we do
# not need to enumerate the per-side variants here. ``"nose"`` covers the
# bridge and tip, both of which the per-region "face" mask drops via the
# unstable-center penalty.
INCLUSIVE_FACE_COMPONENTS: Tuple[str, ...] = ("face", "lips", "nose", "brows")

_COMPOSITE_REGIONS: Mapping[str, Tuple[str, ...]] = {
    INCLUSIVE_FACE_REGION: INCLUSIVE_FACE_COMPONENTS,
}


def is_composite_region(region_name: str) -> bool:
    """True when ``region_name`` is a runtime-composed union, not an atom."""
    return str(region_name) in _COMPOSITE_REGIONS


def composite_components(region_name: str) -> Tuple[str, ...]:
    """Component region names for a composite, or empty tuple for atoms."""
    return tuple(_COMPOSITE_REGIONS.get(str(region_name), ()))


def composite_region_names() -> Tuple[str, ...]:
    """All composite region names this resolver knows about."""
    return tuple(_COMPOSITE_REGIONS.keys())


def is_supported_region(canonical: Mapping[str, Any], region_name: str) -> bool:
    """True iff ``region_name`` resolves either as an atom or a composite.

    For composites we additionally require that *at least one* component
    exists in the canonical bundle, so that an empty composite would be
    rejected upstream by :func:`validate_against_bundle` instead of silently
    producing an empty mask later.
    """
    hard = canonical.get("editability_hard")
    if not isinstance(hard, Mapping):
        return False
    if region_name in hard:
        return True
    components = composite_components(region_name)
    if not components:
        return False
    return any(component in hard for component in components)


def resolve_region_hard_mask(
    canonical: Mapping[str, Any],
    region_name: str,
    *,
    components_override: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Return a uint8 ``[Hu, Wu]`` 0/1 hard mask for ``region_name``.

    Args:
        canonical: the canonical bundle dict (must have ``editability_hard``).
        region_name: an atomic region (e.g. ``"face"``, ``"lips"``) or a
            composite region (e.g. ``"face_inclusive"``).
        components_override: optional explicit list of component names to OR
            together. Useful for tests and for callers that want a custom
            union without registering a new composite.

    Raises:
        KeyError: if the canonical bundle has no ``editability_hard`` at all,
            or if ``region_name`` is neither an atom present in
            ``editability_hard`` nor a known composite, or if a composite has
            no components present in the bundle.
    """
    hard = canonical.get("editability_hard")
    if not isinstance(hard, Mapping):
        raise KeyError(
            "Canonical bundle is missing 'editability_hard'; rebuild the bundle."
        )

    components: Tuple[str, ...]
    if components_override is not None:
        components = tuple(components_override)
    elif region_name in hard:
        return (np.asarray(hard[region_name]) > 0).astype(np.uint8)
    else:
        components = composite_components(region_name)
        if not components:
            raise KeyError(
                f"region_name {region_name!r} is not in editability_hard and is "
                f"not a known composite. Available regions: {sorted(hard.keys())}; "
                f"known composites: {composite_region_names()}."
            )

    layers = []
    missing = []
    for component in components:
        arr = hard.get(component)
        if arr is None:
            missing.append(component)
            continue
        layers.append(np.asarray(arr) > 0)
    if not layers:
        raise KeyError(
            f"Composite region {region_name!r} requires at least one of "
            f"{components}, none of which are present in editability_hard "
            f"(have {sorted(hard.keys())})."
        )
    union = np.logical_or.reduce(layers)
    return union.astype(np.uint8)
