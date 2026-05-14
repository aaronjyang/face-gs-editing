from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.face.canonical_canvas import _draw_disk_weighted, bilinear_sample_rgb
from src.face.types import CanonicalGaussianRecord


def reproject_canonical_to_view(
    records: Sequence[CanonicalGaussianRecord],
    view_key: str,
    image_shape: Sequence[int],
    splat_radius: int = 3,
) -> Dict[str, Any]:
    if splat_radius < 1:
        raise ValueError("splat_radius must be >= 1.")
    height, width = int(image_shape[0]), int(image_shape[1])
    accum = np.zeros((height, width, 3), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    gaussian_samples: List[Dict[str, Any]] = []

    for record in records:
        uv = record.per_view_uv.get(view_key)
        visible = bool(record.per_view_visible.get(view_key, False))
        if not visible or uv is None:
            gaussian_samples.append(
                {
                    "gaussian_id": int(record.gaussian_id),
                    "view_key": view_key,
                    "visible": False,
                    "in_frame": False,
                    "pixel_xy": None,
                    "canonical_rgb": record.canonical_color,
                }
            )
            continue
        x, y = float(uv[0]), float(uv[1])
        in_frame = bool(0.0 <= x < width and 0.0 <= y < height)
        gaussian_samples.append(
            {
                "gaussian_id": int(record.gaussian_id),
                "view_key": view_key,
                "visible": True,
                "in_frame": in_frame,
                "pixel_xy": [x, y],
                "canonical_rgb": record.canonical_color,
            }
        )
        if not in_frame:
            continue
        color = np.asarray(record.canonical_color, dtype=np.float32)
        _draw_disk_weighted(accum, weight_sum, x=x, y=y, color=color, radius=int(splat_radius))

    reprojection_rgb = np.zeros_like(accum, dtype=np.uint8)
    coverage_mask = weight_sum > 0.0
    if np.any(coverage_mask):
        reproj = np.zeros_like(accum, dtype=np.float32)
        reproj[coverage_mask] = accum[coverage_mask] / weight_sum[coverage_mask, None]
        reprojection_rgb = np.clip(np.round(reproj), 0, 255).astype(np.uint8)

    return {
        "reprojection_rgb": reprojection_rgb,
        "coverage_mask": coverage_mask.astype(np.uint8),
        "gaussian_samples": gaussian_samples,
    }


def compute_roundtrip_metrics(
    image_rgb: np.ndarray,
    face_mask: np.ndarray,
    gaussian_samples: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    face_mask_bool = face_mask.astype(bool)
    per_gaussian = []
    l1_values: List[float] = []
    l2_values: List[float] = []
    in_mask_visible_count = 0

    for sample in gaussian_samples:
        record = dict(sample)
        if not sample["visible"] or not sample["in_frame"] or sample["pixel_xy"] is None:
            record.update({"inside_mask": False, "l1": None, "l2": None})
            per_gaussian.append(record)
            continue
        x, y = float(sample["pixel_xy"][0]), float(sample["pixel_xy"][1])
        xi = min(max(int(round(x)), 0), image_rgb.shape[1] - 1)
        yi = min(max(int(round(y)), 0), image_rgb.shape[0] - 1)
        inside_mask = bool(face_mask_bool[yi, xi])
        if not inside_mask:
            record.update({"inside_mask": False, "l1": None, "l2": None})
            per_gaussian.append(record)
            continue

        observed_rgb = bilinear_sample_rgb(image_rgb, u=x, v=y)
        canonical_rgb = np.asarray(sample["canonical_rgb"], dtype=np.float32)
        diff = observed_rgb - canonical_rgb
        l1 = float(np.mean(np.abs(diff)))
        l2 = float(np.sqrt(np.mean(diff * diff)))
        record.update(
            {
                "inside_mask": True,
                "l1": l1,
                "l2": l2,
                "observed_rgb": observed_rgb.astype(np.float32).tolist(),
            }
        )
        per_gaussian.append(record)
        l1_values.append(l1)
        l2_values.append(l2)
        in_mask_visible_count += 1

    mask_area = int(face_mask_bool.sum())
    return {
        "metric_type": "point_sample",
        "per_gaussian": per_gaussian,
        "num_gaussians_total": int(len(gaussian_samples)),
        "num_gaussians_in_mask": int(in_mask_visible_count),
        "mean_l1": float(np.mean(l1_values)) if l1_values else None,
        "median_l1": float(np.median(l1_values)) if l1_values else None,
        "max_l1": float(np.max(l1_values)) if l1_values else None,
        "mean_l2": float(np.mean(l2_values)) if l2_values else None,
        "coverage_ratio_gaussian": float(in_mask_visible_count / max(1, len(gaussian_samples))),
        "mask_area_pixels": mask_area,
    }


def compute_masked_splat_metrics(
    image_rgb: np.ndarray,
    reprojection_rgb: np.ndarray,
    face_mask: np.ndarray,
    coverage_mask: np.ndarray,
) -> Dict[str, Any]:
    face_mask_bool = face_mask.astype(bool)
    coverage_mask_bool = coverage_mask.astype(bool)
    in_face_and_covered = np.logical_and(face_mask_bool, coverage_mask_bool)

    diff = image_rgb.astype(np.float32) - reprojection_rgb.astype(np.float32)
    l1_map = np.mean(np.abs(diff), axis=2)
    l2_map = np.sqrt(np.mean(diff * diff, axis=2))

    face_pixels = int(face_mask_bool.sum())
    covered_face_pixels = int(in_face_and_covered.sum())
    uncovered_face_pixels = max(0, face_pixels - covered_face_pixels)
    coverage_ratio_face_pixels = float(covered_face_pixels / max(1, face_pixels))
    hole_ratio_face_pixels = float(uncovered_face_pixels / max(1, face_pixels))

    masked_l1_all = l1_map[face_mask_bool]
    masked_l2_all = l2_map[face_mask_bool]
    masked_l1_covered = l1_map[in_face_and_covered]
    masked_l2_covered = l2_map[in_face_and_covered]

    return {
        "metric_type": "splat_image",
        "mask_area_pixels": face_pixels,
        "covered_face_pixels": covered_face_pixels,
        "coverage_ratio_face_pixels": coverage_ratio_face_pixels,
        "hole_ratio_face_pixels": hole_ratio_face_pixels,
        "mean_l1_face_mask_all": float(np.mean(masked_l1_all)) if masked_l1_all.size else None,
        "median_l1_face_mask_all": float(np.median(masked_l1_all)) if masked_l1_all.size else None,
        "max_l1_face_mask_all": float(np.max(masked_l1_all)) if masked_l1_all.size else None,
        "mean_l2_face_mask_all": float(np.mean(masked_l2_all)) if masked_l2_all.size else None,
        "mean_l1_face_mask_covered": float(np.mean(masked_l1_covered)) if masked_l1_covered.size else None,
        "median_l1_face_mask_covered": float(np.median(masked_l1_covered)) if masked_l1_covered.size else None,
        "max_l1_face_mask_covered": float(np.max(masked_l1_covered)) if masked_l1_covered.size else None,
        "mean_l2_face_mask_covered": float(np.mean(masked_l2_covered)) if masked_l2_covered.size else None,
    }


def _error_heatmap(diff_map: np.ndarray) -> np.ndarray:
    if diff_map.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    max_val = float(np.max(diff_map))
    if max_val <= 1e-8:
        normalized = np.zeros_like(diff_map, dtype=np.float32)
    else:
        normalized = (diff_map / max_val).astype(np.float32)
    heat = np.zeros((*diff_map.shape, 3), dtype=np.uint8)
    heat[..., 0] = np.clip(np.round(255.0 * normalized), 0, 255).astype(np.uint8)
    heat[..., 1] = np.clip(np.round(255.0 * (1.0 - np.abs(normalized - 0.5) * 2.0)), 0, 255).astype(np.uint8)
    heat[..., 2] = np.clip(np.round(255.0 * (1.0 - normalized)), 0, 255).astype(np.uint8)
    return heat


def build_roundtrip_visualizations(
    image_rgb: np.ndarray,
    reprojection_rgb: np.ndarray,
    face_mask: np.ndarray,
    bbox_xyxy: Sequence[int],
) -> Dict[str, np.ndarray]:
    x0, y0, x1, y1 = [int(v) for v in bbox_xyxy]
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(image_rgb.shape[1], x1)
    y1 = min(image_rgb.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        x0, y0, x1, y1 = 0, 0, image_rgb.shape[1], image_rgb.shape[0]

    diff = np.abs(image_rgb.astype(np.float32) - reprojection_rgb.astype(np.float32))
    l1_map = np.mean(diff, axis=2)
    masked_l1 = l1_map * (face_mask > 0)
    heatmap = _error_heatmap(masked_l1)

    crop_raw = image_rgb[y0:y1, x0:x1]
    crop_reproj = reprojection_rgb[y0:y1, x0:x1]
    crop_heat = heatmap[y0:y1, x0:x1]
    comparison = np.concatenate([crop_raw, crop_reproj, crop_heat], axis=1)
    return {
        "comparison": comparison,
        "heatmap": heatmap,
    }

