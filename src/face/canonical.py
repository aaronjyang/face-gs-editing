from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from src.face.types import CanonicalAnchor


def _view_key(view: Dict[str, Any]) -> str:
    camera_id = view.get("camera_id")
    if camera_id:
        return str(camera_id)
    return f"view_{int(view['image_idx'])}"


def _safe_normalize(value: float, denom: float) -> float:
    if denom <= 0.0:
        return 0.0
    return float(value) / float(denom)


def select_canonical_anchor(
    face_views: Sequence[Dict[str, Any]],
    matched_views: Sequence[Dict[str, Any]],
    canonical_view_idx: Optional[int] = None,
) -> CanonicalAnchor:
    if not face_views:
        raise ValueError("face_views is empty.")
    if len(face_views) != len(matched_views):
        raise ValueError("face_views and matched_views must have the same length.")

    if canonical_view_idx is not None:
        if canonical_view_idx < 0 or canonical_view_idx >= len(face_views):
            raise ValueError(f"canonical_view_idx {canonical_view_idx} out of range.")
        idx = int(canonical_view_idx)
        fv = face_views[idx]
        return CanonicalAnchor(
            view_index=idx,
            image_idx=int(fv["image_idx"]),
            view_key=_view_key(fv),
            camera_id=fv.get("camera_id"),
            raw_image_path=Path(fv["raw_image_path"]).resolve(),
            bbox_xyxy=fv.get("bbox_xyxy"),
            score=1.0,
            score_terms={"manual_override": 1.0},
        )

    max_face_pixels = max(float(v.get("face_pixel_count", 0.0)) for v in face_views)
    max_conf = max(float(v.get("face_confidence", 0.0)) for v in face_views)
    max_hits = max(float(v.get("gaussian_face_hits", 0.0)) for v in face_views)

    best_idx = 0
    best_score = -1.0
    best_terms: Dict[str, float] = {}
    for idx, fv in enumerate(face_views):
        terms = {
            "face_pixels_norm": _safe_normalize(float(fv.get("face_pixel_count", 0.0)), max_face_pixels),
            "face_confidence_norm": _safe_normalize(float(fv.get("face_confidence", 0.0)), max_conf),
            "gaussian_hits_norm": _safe_normalize(float(fv.get("gaussian_face_hits", 0.0)), max_hits),
        }
        # Keep weighting simple and transparent for the first canonical backend.
        score = 0.5 * terms["face_pixels_norm"] + 0.3 * terms["face_confidence_norm"] + 0.2 * terms["gaussian_hits_norm"]
        if score > best_score:
            best_idx = idx
            best_score = score
            best_terms = terms

    selected = face_views[best_idx]
    return CanonicalAnchor(
        view_index=int(best_idx),
        image_idx=int(selected["image_idx"]),
        view_key=_view_key(selected),
        camera_id=selected.get("camera_id"),
        raw_image_path=Path(selected["raw_image_path"]).resolve(),
        bbox_xyxy=selected.get("bbox_xyxy"),
        score=float(best_score),
        score_terms=best_terms,
    )
