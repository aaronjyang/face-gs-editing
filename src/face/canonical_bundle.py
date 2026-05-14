from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from src.face.mesh_proxy import load_face_surface_proxy
from src.face.types import CanonicalGaussianRecord


EDITABILITY_DIR_NAME = "canonical_editability"
HARD_EDITABILITY_DIR_NAME = "canonical_editability_hard"
# Soft-map fallback threshold when no hard masks are persisted on disk. Bundles
# built before the hard/soft decoupling only have the soft map, so we synthesize
# an approximate hard mask by thresholding the soft map. The 0.05 floor matches
# the ``EDIT_THRESHOLD`` used elsewhere as the "is this region active at all"
# floor and is intentionally permissive: the hard mask is meant to cover any
# eligible texel; the runtime ``hard_composite_full_uv`` will still reject the
# region if it is structurally empty.
_FALLBACK_SOFT_HARD_THRESHOLD = 0.05


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_canonical_backend(name: Optional[str]) -> str:
    if name is None:
        return "unknown"
    normalized = str(name).strip().lower()
    if normalized in {"uv", "mesh", "uvmesh"}:
        return "uv_mesh"
    return normalized


def load_canonical_records(mapping: Dict[str, Any]) -> List[CanonicalGaussianRecord]:
    records: List[CanonicalGaussianRecord] = []
    for row in mapping["records"]:
        records.append(
            CanonicalGaussianRecord(
                gaussian_id=int(row["gaussian_id"]),
                position_xyz=row["position_xyz"],
                canonical_uv=row.get("canonical_uv"),
                canonical_depth=row.get("canonical_depth"),
                canonical_visible=bool(row.get("canonical_visible", False)),
                canonical_color=row["canonical_color"],
                support_count=int(row.get("support_count", 0)),
                support_view_keys=row.get("support_view_keys", []),
                per_view_uv=row.get("per_view_uv", {}),
                per_view_visible=row.get("per_view_visible", {}),
                per_view_inside_mask=row.get("per_view_inside_mask", {}),
                canonical_backend=normalize_canonical_backend(row.get("canonical_backend")),
                canonical_weight=float(row.get("canonical_weight", 0.0)),
                canonical_source_views=row.get("canonical_source_views", []),
                canonical_support_confidence=float(row.get("canonical_support_confidence", 0.0)),
                region_membership=row.get("region_membership", {}),
                mesh_face_index=row.get("mesh_face_index"),
                mesh_barycentric=row.get("mesh_barycentric"),
                canonical_radius_px=row.get("canonical_radius_px"),
                canonical_conic=row.get("canonical_conic"),
                canonical_opacity=row.get("canonical_opacity"),
            )
        )
    return records


def load_editability_maps(canonical_dir: Path) -> Dict[str, np.ndarray]:
    """Load per-region editability maps written as uint16 PNGs in
    `canonical_editability/<region>.png`. Returns float32 in [0, 1]."""
    # Lazy-import cv2 so importers that only need module-level constants
    # (e.g. the Stage 1 LLM compile script that runs in a slim env) don't
    # have to take a hard dep on OpenCV.
    import cv2  # noqa: PLC0415 -- intentional lazy import

    editability_dir = Path(canonical_dir) / EDITABILITY_DIR_NAME
    maps: Dict[str, np.ndarray] = {}
    if not editability_dir.exists():
        return maps
    for path in sorted(editability_dir.glob("*.png")):
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        if raw.dtype == np.uint16:
            float_map = raw.astype(np.float32) / 65535.0
        else:
            float_map = raw.astype(np.float32) / 255.0
        maps[path.stem] = np.clip(float_map, 0.0, 1.0).astype(np.float32)
    return maps


def _synthesize_hard_from_soft(
    editability: Dict[str, np.ndarray],
    threshold: float = _FALLBACK_SOFT_HARD_THRESHOLD,
) -> Dict[str, np.ndarray]:
    """Build a per-region binary mask from a soft editability dict.

    Used as a back-compat path for bundles built before the hard/soft
    decoupling. The result is a uint8 0/1 array per region.
    """
    return {
        name: (arr > float(threshold)).astype(np.uint8)
        for name, arr in editability.items()
    }


def load_hard_editability_maps(canonical_dir: Path) -> Dict[str, np.ndarray]:
    """Load per-region hard editability maps (binary 0/255 PNG) from
    ``canonical_editability_hard/<region>.png``.

    Returns a dict ``{region: uint8 [H, W] in {0, 1}}``. Empty if the
    directory is absent (caller should synthesize from the soft map).
    """
    import cv2  # noqa: PLC0415 -- intentional lazy import (see load_editability_maps)

    hard_dir = Path(canonical_dir) / HARD_EDITABILITY_DIR_NAME
    maps: Dict[str, np.ndarray] = {}
    if not hard_dir.exists():
        return maps
    for path in sorted(hard_dir.glob("*.png")):
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        if raw.ndim == 3:
            raw = raw[..., 0]
        maps[path.stem] = (raw > 0).astype(np.uint8)
    return maps


def load_canonical_bundle(canonical_dir: Path) -> Dict[str, Any]:
    canonical_dir = Path(canonical_dir).expanduser().resolve()
    mapping = _read_json(canonical_dir / "canonical_mapping.json")
    if isinstance(mapping, dict) and "canonical_backend" in mapping:
        mapping = {**mapping, "canonical_backend": normalize_canonical_backend(mapping.get("canonical_backend"))}
    anchor_meta = _read_json(canonical_dir / "canonical_anchor.json")
    if isinstance(anchor_meta, dict) and "canonical_backend" in anchor_meta:
        anchor_meta = {**anchor_meta, "canonical_backend": normalize_canonical_backend(anchor_meta.get("canonical_backend"))}
    meta_path = canonical_dir / "canonical_meta.json"
    meta = _read_json(meta_path) if meta_path.exists() else {}
    if isinstance(meta, dict) and "canonical_backend" in meta:
        meta = {**meta, "canonical_backend": normalize_canonical_backend(meta.get("canonical_backend"))}
    canvas_rgba = np.asarray(Image.open(canonical_dir / "canonical_canvas.png"))
    face_mask = np.asarray(Image.open(canonical_dir / "canonical_face_mask.png").convert("L"))
    projection_mask_path = canonical_dir / "canonical_projection_mask.png"
    projection_mask = (
        np.asarray(Image.open(projection_mask_path).convert("L"))
        if projection_mask_path.exists()
        else (
            (canvas_rgba[..., 3] > 0).astype(np.uint8) * 255
            if canvas_rgba.ndim == 3 and canvas_rgba.shape[-1] == 4
            else face_mask.copy()
        )
    )
    holes = np.asarray(Image.open(canonical_dir / "canonical_canvas_holes.png").convert("L"))
    editability = load_editability_maps(canonical_dir)
    editability_hard = load_hard_editability_maps(canonical_dir)
    if not editability_hard and editability:
        # Older bundles do not persist a hard channel; synthesize it from the
        # soft map at the same threshold the conditioning pack uses to decide
        # "is this region active". Print a one-line note so the deprecation is
        # visible in the build logs.
        print(
            "[warn] canonical_bundle: canonical_editability_hard/ directory missing; "
            "synthesizing hard masks from soft map at threshold "
            f"{_FALLBACK_SOFT_HARD_THRESHOLD}. Rebuild the canonical bundle to "
            "persist binary hard masks alongside the soft quality map."
        )
        editability_hard = _synthesize_hard_from_soft(editability)
    owner_view_path = canonical_dir / "canonical_owner_view.png"
    canonical_owner_view = (
        np.asarray(Image.open(owner_view_path).convert("RGB"))
        if owner_view_path.exists()
        else None
    )

    surface_proxy = None
    surface_proxy_meta = meta.get("surface_proxy")
    if isinstance(surface_proxy_meta, dict) and surface_proxy_meta.get("mesh_path"):
        surface_proxy = load_face_surface_proxy(surface_proxy_meta["mesh_path"])
    return {
        "mapping": mapping,
        "anchor_meta": anchor_meta,
        "meta": meta,
        "training_metadata": meta.get("training_metadata", {}),
        "face_parsing_backend": meta.get("face_parsing_backend", "none"),
        "face_parsing_weights": meta.get("face_parsing_weights"),
        "parsing_thresholds": meta.get("parsing_thresholds"),
        "records": load_canonical_records(mapping),
        "canvas_rgba": canvas_rgba,
        "canvas_rgb": canvas_rgba[..., :3],
        "alpha": canvas_rgba[..., 3] if canvas_rgba.shape[-1] == 4 else np.ones(canvas_rgba.shape[:2], dtype=np.uint8) * 255,
        "face_mask": face_mask,
        "projection_mask": projection_mask,
        "holes": holes,
        "editability": editability,
        "editability_hard": editability_hard,
        "crop_xyxy": mapping.get("crop_xyxy", [0, 0, canvas_rgba.shape[1], canvas_rgba.shape[0]]),
        "surface_proxy": surface_proxy,
        "surface_proxy_meta": surface_proxy_meta,
        "canonical_owner_view": canonical_owner_view,
    }


def ensure_canonical_mask_bundle(canonical: Dict[str, Any], target_region: Optional[str] = None) -> None:
    editability = canonical.get("editability", {})
    editability_hard = canonical.get("editability_hard", {})
    if not editability:
        raise ValueError("Canonical bundle is missing the canonical_editability/ directory.")
    face_map = editability.get("face")
    if face_map is None or not np.any(face_map > 0.05):
        raise ValueError("Canonical bundle full_face editability map is empty.")
    preserve_map = editability.get("preserve")
    if preserve_map is None:
        raise ValueError("Canonical bundle is missing the 'preserve' editability map.")
    if target_region is None:
        return
    target_map = editability.get(target_region)
    if target_map is None:
        raise KeyError(f"Canonical bundle does not define editability region '{target_region}'.")
    if not np.any(target_map > 0.05):
        raise ValueError(f"Canonical bundle region '{target_region}' has an empty editability map.")
    # Hard mask checks. Fall back to the soft map when the hard channel is
    # absent (older bundles); ``load_canonical_bundle`` already synthesized a
    # fallback so an empty ``editability_hard`` dict means the soft map was
    # also empty, which is already covered above.
    if editability_hard:
        target_hard = editability_hard.get(target_region)
        if target_hard is None:
            raise KeyError(
                f"Canonical bundle hard editability is missing region '{target_region}'."
            )
        if not np.any(target_hard > 0):
            raise ValueError(
                f"Canonical bundle region '{target_region}' has an empty hard editability mask."
            )
