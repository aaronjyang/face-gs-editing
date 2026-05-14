from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np


def _centroid(mask: np.ndarray) -> Optional[Sequence[float]]:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    return [float(np.mean(xs)), float(np.mean(ys))]


def _centroid_distance(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(np.linalg.norm(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))


def compute_edit_metrics(
    baseline_rgb: np.ndarray,
    edited_rgb: np.ndarray,
    face_mask: Optional[np.ndarray] = None,
    target_mask: Optional[np.ndarray] = None,
    delta_threshold: float = 1.0,
) -> Dict[str, Any]:
    delta = np.mean(np.abs(edited_rgb.astype(np.float32) - baseline_rgb.astype(np.float32)), axis=2)
    changed_mask = delta > float(delta_threshold)
    total_changed = int(changed_mask.sum())
    mean_delta = float(delta.mean())
    max_delta = float(delta.max()) if delta.size else 0.0
    mean_delta_where_changed = float(delta[changed_mask].mean()) if total_changed > 0 else 0.0
    delta_energy = float(delta[changed_mask].sum()) if total_changed > 0 else 0.0
    changed_centroid = _centroid(changed_mask)

    result = {
        "total_changed_pixels": total_changed,
        "changed_area_pixels": total_changed,
        "mean_pixel_delta": round(mean_delta, 4),
        "max_pixel_delta": round(max_delta, 4),
        "mean_delta_where_changed": round(mean_delta_where_changed, 4),
        "delta_energy": round(delta_energy, 4),
        "edit_centroid_xy": changed_centroid,
        "changed_inside_face": 0,
        "changed_outside_face": total_changed,
        "inside_face_ratio": 0.0,
        "energy_inside_face_ratio": 0.0,
        "energy_outside_face_ratio": 1.0 if total_changed > 0 else 0.0,
        "face_mask_pixels": 0,
        "changed_inside_target": 0,
        "changed_outside_target": total_changed,
        "inside_target_ratio": 0.0,
        "energy_inside_target_ratio": 0.0,
        "energy_outside_target_ratio": 1.0 if total_changed > 0 else 0.0,
        "target_mask_pixels": 0,
        "target_centroid_xy": None,
        "target_centroid_error": None,
        "target_area_ratio": 0.0,
        "target_coverage_ratio": 0.0,
    }

    if face_mask is not None:
        face_bool = face_mask.astype(bool)
        changed_inside_face = int(np.logical_and(changed_mask, face_bool).sum())
        delta_inside_face = float(delta[np.logical_and(changed_mask, face_bool)].sum()) if total_changed > 0 else 0.0
        result.update(
            {
                "changed_inside_face": changed_inside_face,
                "changed_outside_face": max(0, total_changed - changed_inside_face),
                "inside_face_ratio": round(changed_inside_face / max(1, total_changed), 4),
                "energy_inside_face_ratio": round(delta_inside_face / max(1e-8, delta_energy), 4),
                "energy_outside_face_ratio": round(max(delta_energy - delta_inside_face, 0.0) / max(1e-8, delta_energy), 4),
                "face_mask_pixels": int(face_bool.sum()),
            }
        )

    if target_mask is not None:
        target_bool = target_mask.astype(bool)
        changed_inside_target = int(np.logical_and(changed_mask, target_bool).sum())
        delta_inside_target = float(delta[np.logical_and(changed_mask, target_bool)].sum()) if total_changed > 0 else 0.0
        target_centroid = _centroid(target_bool)
        target_pixels = int(target_bool.sum())
        result.update(
            {
                "changed_inside_target": changed_inside_target,
                "changed_outside_target": max(0, total_changed - changed_inside_target),
                "inside_target_ratio": round(changed_inside_target / max(1, total_changed), 4),
                "energy_inside_target_ratio": round(delta_inside_target / max(1e-8, delta_energy), 4),
                "energy_outside_target_ratio": round(max(delta_energy - delta_inside_target, 0.0) / max(1e-8, delta_energy), 4),
                "target_mask_pixels": target_pixels,
                "target_centroid_xy": target_centroid,
                "target_centroid_error": _centroid_distance(changed_centroid, target_centroid),
                "target_area_ratio": round(total_changed / max(1, target_pixels), 4),
                "target_coverage_ratio": round(changed_inside_target / max(1, target_pixels), 4),
            }
        )

    return result


def aggregate_edit_metrics(per_view_stats: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    changed_counts = [float(stat["total_changed_pixels"]) for stat in per_view_stats]
    mean_deltas = [float(stat["mean_pixel_delta"]) for stat in per_view_stats]
    inside_face = [float(stat["inside_face_ratio"]) for stat in per_view_stats if stat["face_mask_pixels"] > 0]
    inside_target = [float(stat["inside_target_ratio"]) for stat in per_view_stats if stat["target_mask_pixels"] > 0]
    energy_inside_target = [
        float(stat["energy_inside_target_ratio"]) for stat in per_view_stats if stat["target_mask_pixels"] > 0
    ]
    energy_outside_target = [
        float(stat["energy_outside_target_ratio"]) for stat in per_view_stats if stat["target_mask_pixels"] > 0
    ]
    centroids = [stat["edit_centroid_xy"] for stat in per_view_stats if stat.get("edit_centroid_xy") is not None]
    areas = [float(stat["changed_area_pixels"]) for stat in per_view_stats]
    target_centroid_errors = [
        float(stat["target_centroid_error"])
        for stat in per_view_stats
        if stat.get("target_centroid_error") is not None
    ]
    target_area_ratios = [float(stat["target_area_ratio"]) for stat in per_view_stats if stat["target_mask_pixels"] > 0]
    target_coverage = [float(stat["target_coverage_ratio"]) for stat in per_view_stats if stat["target_mask_pixels"] > 0]
    centroid_std_x = float(np.std([centroid[0] for centroid in centroids])) if centroids else 0.0
    centroid_std_y = float(np.std([centroid[1] for centroid in centroids])) if centroids else 0.0
    return {
        "views_with_visible_edit": int(sum(1 for count in changed_counts if count > 50)),
        "views_total": int(len(per_view_stats)),
        "mean_changed_pixels": float(np.mean(changed_counts)) if changed_counts else 0.0,
        "std_changed_pixels": float(np.std(changed_counts)) if changed_counts else 0.0,
        "mean_pixel_delta": float(np.mean(mean_deltas)) if mean_deltas else 0.0,
        "mean_inside_face_ratio": float(np.mean(inside_face)) if inside_face else 0.0,
        "mean_inside_target_ratio": float(np.mean(inside_target)) if inside_target else 0.0,
        "mean_energy_inside_target_ratio": float(np.mean(energy_inside_target)) if energy_inside_target else 0.0,
        "mean_energy_outside_target_ratio": float(np.mean(energy_outside_target)) if energy_outside_target else 0.0,
        "mean_changed_area_pixels": float(np.mean(areas)) if areas else 0.0,
        "std_changed_area_pixels": float(np.std(areas)) if areas else 0.0,
        "edit_centroid_std_x": centroid_std_x,
        "edit_centroid_std_y": centroid_std_y,
        "mean_target_centroid_error": float(np.mean(target_centroid_errors)) if target_centroid_errors else 0.0,
        "mean_target_area_ratio": float(np.mean(target_area_ratios)) if target_area_ratios else 0.0,
        "mean_target_coverage_ratio": float(np.mean(target_coverage)) if target_coverage else 0.0,
    }
