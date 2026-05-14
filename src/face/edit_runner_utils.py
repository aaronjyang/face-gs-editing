from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.face.mesh_proxy import project_texture_to_view
from src.face.types import CanonicalGaussianRecord
from src.ns.render_helpers import render_view


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def valid_face_views(face_views: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    valid = [view for view in face_views if bool(view.get("valid_face_view", False))]
    if not valid:
        raise ValueError("Face bundle does not contain any valid_face_view entries.")
    return valid


def prompt_slug(prompt: str) -> str:
    slug = prompt.lower().strip()
    for ch in (" ", ",", "'", '"', ".", "!", "?", ";", ":"):
        slug = slug.replace(ch, "_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")[:60]


def crop_bounds(
    bbox_xyxy: Sequence[int],
    image_shape: Tuple[int, int],
    pad: int = 20,
) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = [int(v) for v in bbox_xyxy]
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(image_shape[1], x1 + pad)
    y1 = min(image_shape[0], y1 + pad)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, image_shape[1], image_shape[0])
    return (x0, y0, x1, y1)


def face_crop_strip(
    ref: np.ndarray,
    baseline: np.ndarray,
    edited: np.ndarray,
    diff: np.ndarray,
    bbox: Sequence[int],
    img_shape: Tuple[int, int],
) -> np.ndarray:
    x0, y0, x1, y1 = crop_bounds(bbox, img_shape)
    parts = [ref[y0:y1, x0:x1], baseline[y0:y1, x0:x1], edited[y0:y1, x0:x1], diff[y0:y1, x0:x1]]
    return np.concatenate(parts, axis=1)


def masked_diff(a: np.ndarray, b: np.ndarray, mask: np.ndarray, amplify: float = 5.0) -> np.ndarray:
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    diff = np.clip(diff * amplify, 0, 255).astype(np.uint8)
    mask_3d = np.stack([mask] * 3, axis=-1) if mask.ndim == 2 else mask
    return (diff * (mask_3d > 0)).astype(np.uint8)


def render_rgb_uint8(pipeline: Any, camera: Any) -> np.ndarray:
    rendered = render_view(pipeline, camera)
    rgb = rendered["rgb"]
    if rgb.dtype != np.uint8:
        if rgb.max() <= 1.0:
            rgb = (rgb * 255).clip(0, 255).astype(np.uint8)
        else:
            rgb = rgb.clip(0, 255).astype(np.uint8)
    return rgb


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return (mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    return cv2.dilate((mask > 0).astype(np.uint8) * 255, kernel, iterations=1)


def _conic_matrix(conic: Optional[Sequence[float]]) -> Optional[np.ndarray]:
    if conic is None:
        return None
    conic_arr = np.asarray(conic, dtype=np.float32).reshape(-1)
    if conic_arr.size == 3:
        a, b, c = float(conic_arr[0]), float(conic_arr[1]), float(conic_arr[2])
        return np.asarray([[a, b], [b, c]], dtype=np.float32)
    if conic_arr.size == 4:
        return conic_arr.reshape(2, 2).astype(np.float32)
    return None


def _splat_ellipse(
    mask: np.ndarray,
    cx: float,
    cy: float,
    radius_px: float,
    conic: Optional[np.ndarray],
    weight: float,
) -> None:
    """Additive weighted ellipse onto `mask` (float32)."""
    height, width = mask.shape
    r = max(float(radius_px), 1.0)
    ysize, xsize = int(np.ceil(3.0 * r)), int(np.ceil(3.0 * r))
    x0 = max(0, int(np.floor(cx - xsize)))
    y0 = max(0, int(np.floor(cy - ysize)))
    x1 = min(width, int(np.ceil(cx + xsize)) + 1)
    y1 = min(height, int(np.ceil(cy + ysize)) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1]
    dx = xs - cx
    dy = ys - cy
    if conic is not None:
        q = conic[0, 0] * dx * dx + 2.0 * conic[0, 1] * dx * dy + conic[1, 1] * dy * dy
    else:
        q = (dx * dx + dy * dy) / (r * r)
    coverage = np.exp(-0.5 * np.clip(q, 0.0, 25.0)).astype(np.float32)
    patch = mask[y0:y1, x0:x1]
    np.maximum(patch, coverage * float(weight), out=patch)
    mask[y0:y1, x0:x1] = patch


def _target_region_names(target_region: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(target_region, str):
        return [target_region]
    return [str(name) for name in target_region]


def _membership_for_target_regions(
    record: CanonicalGaussianRecord,
    target_region: Union[str, Sequence[str]],
) -> float:
    return float(
        max(
            (float(record.region_membership.get(name, 0.0)) for name in _target_region_names(target_region)),
            default=0.0,
        )
    )


def rasterize_view_region_mask(
    records: Sequence[CanonicalGaussianRecord],
    view_key: str,
    image_shape: Sequence[int],
    target_region: Union[str, Sequence[str]],
    threshold: float = 0.05,
    default_radius_px: float = 4.0,
) -> np.ndarray:
    """Weighted elliptical splat of Gaussian `region_membership[target_region]`.

    Uses per-record `canonical_radius_px` and `canonical_conic` (both written
    at canonical build time) when available. The output is a float32 [0, 1]
    mask -- the same "edit_weight" convention used in UV space.
    """
    height, width = int(image_shape[0]), int(image_shape[1])
    out = np.zeros((height, width), dtype=np.float32)
    for record in records:
        weight = _membership_for_target_regions(record, target_region)
        if weight < float(threshold):
            continue
        uv = record.per_view_uv.get(view_key)
        if uv is None or not record.per_view_visible.get(view_key, False):
            continue
        if not record.per_view_inside_mask.get(view_key, False):
            continue
        cx = float(uv[0])
        cy = float(uv[1])
        if not (0.0 <= cx < width and 0.0 <= cy < height):
            continue
        radius = float(record.canonical_radius_px) if record.canonical_radius_px is not None else float(default_radius_px)
        conic = _conic_matrix(record.canonical_conic)
        _splat_ellipse(out, cx, cy, radius, conic, weight)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def canonical_region_masks(
    canonical: Dict[str, Any],
    target_region: Union[str, Sequence[str]],
) -> Dict[str, np.ndarray]:
    """Return the canonical masks needed for one edit.

    `face`: uint8 hard face mask for the canonical canvas.
    `preserve`: float32 [0, 1] where we must not edit.
    `edit_weight`: float32 [0, 1] editability map for `target_region`.
    """
    editability: Dict[str, np.ndarray] = canonical.get("editability", {})
    if not editability:
        raise ValueError("Canonical bundle has no editability maps.")
    target_regions = _target_region_names(target_region)
    missing = [name for name in target_regions if name not in editability]
    if missing:
        raise KeyError(f"Canonical bundle does not define editability for {missing!r}.")
    edit_weight = np.maximum.reduce([editability[name].astype(np.float32) for name in target_regions])
    face_weight = editability.get("face")
    if face_weight is None:
        face_weight = canonical.get("face_mask", np.ones_like(edit_weight)).astype(np.float32) / 255.0
    face_mask_uint8 = (face_weight > 0.05).astype(np.uint8) * 255
    preserve = editability.get(
        "preserve",
        (1.0 - np.clip(face_weight, 0.0, 1.0)).astype(np.float32),
    ).astype(np.float32)
    return {
        "face": face_mask_uint8,
        "edit_weight": edit_weight,
        "preserve": preserve,
    }


def project_signal_to_view(
    canonical: Dict[str, Any],
    signal: np.ndarray,
    view_key: str,
    camera: Any,
    image_shape: Sequence[int],
    face_mask: Optional[np.ndarray],
    valid_mask: Optional[np.ndarray] = None,
    fill_small_holes: bool = False,
    small_hole_radius_px: int = 3,
    return_trusted_mask: bool = False,
    trusted_erode_px: int = 1,
) -> Any:
    """Project a canonical UV signal into view space.

    When ``return_trusted_mask`` is True, the function returns
    ``(projected, trusted_mask)`` instead of just ``projected`` so callers can
    build a conservative supervision mask.
    """
    backend = canonical["mapping"].get("canonical_backend", canonical["meta"].get("canonical_backend"))
    surface_proxy = canonical.get("surface_proxy")
    if backend != "uv_mesh" or surface_proxy is None:
        raise ValueError(f"Unsupported canonical backend for projection: {backend}")
    result = project_texture_to_view(
        texture=signal,
        proxy=surface_proxy,
        camera=camera,
        image_shape=image_shape,
        valid_mask=valid_mask if valid_mask is not None else canonical.get("projection_mask", canonical["face_mask"]),
        fill_small_holes=bool(fill_small_holes),
        small_hole_radius_px=int(small_hole_radius_px),
        return_trusted_mask=bool(return_trusted_mask),
        trusted_erode_px=int(trusted_erode_px),
    )
    if return_trusted_mask:
        projected, _coverage, trusted = result
    else:
        projected, _coverage = result
        trusted = None
    if face_mask is not None:
        face_bool = face_mask > 0
        if projected.ndim == 2:
            projected = projected.astype(np.float32)
            projected[~face_bool] = 0.0
        else:
            projected = projected.copy()
            projected[~face_bool] = 0
        if trusted is not None:
            trusted = trusted.copy()
            trusted[~face_bool] = 0
    if return_trusted_mask:
        return projected, trusted
    return projected


def project_target_view_mask(
    canonical: Dict[str, Any],
    target_region: Union[str, Sequence[str]],
    view_key: str,
    camera: Any,
    image_shape: Sequence[int],
    face_mask: Optional[np.ndarray],
) -> np.ndarray:
    """Project the canonical float `edit_weight` to view space.

    Falls back to a per-Gaussian elliptical splat when the mesh projection
    yields nothing. Aborts if both paths produce an empty mask so the caller
    never silently paints the entire frame.
    """
    masks = canonical_region_masks(canonical, target_region)
    edit_weight = masks["edit_weight"]
    projected: Optional[np.ndarray] = None
    if np.any(edit_weight > 0.05):
        try:
            projected = project_signal_to_view(
                canonical=canonical,
                signal=(edit_weight * 255.0).astype(np.float32),
                view_key=view_key,
                camera=camera,
                image_shape=image_shape,
                face_mask=face_mask,
                valid_mask=canonical.get("projection_mask"),
            )
            projected = np.clip(projected.astype(np.float32) / 255.0, 0.0, 1.0)
        except Exception:
            projected = None

    if projected is None or not np.any(projected > 0.05):
        projected = rasterize_view_region_mask(
            records=canonical["records"],
            view_key=view_key,
            image_shape=image_shape,
            target_region=target_region,
        )
        if face_mask is not None:
            projected = projected * (face_mask > 0).astype(np.float32)

    if not np.any(projected > 0.05):
        raise RuntimeError(
            f"project_target_view_mask: region '{target_region}' produced an empty "
            f"view mask for view '{view_key}'; aborting to prevent silent full-canvas edit"
        )
    return projected.astype(np.float32)
