from dataclasses import asdict
from typing import List, Optional, Sequence

import numpy as np

from src.face.types import CanonicalGaussianRecord


def bilinear_sample_rgb(image_rgb: np.ndarray, u: float, v: float) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    if u < 0.0 or v < 0.0 or u > (width - 1) or v > (height - 1):
        return np.zeros((3,), dtype=np.float32)

    x0 = int(np.floor(u))
    y0 = int(np.floor(v))
    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)
    dx = float(u - x0)
    dy = float(v - y0)

    c00 = image_rgb[y0, x0].astype(np.float32)
    c10 = image_rgb[y0, x1].astype(np.float32)
    c01 = image_rgb[y1, x0].astype(np.float32)
    c11 = image_rgb[y1, x1].astype(np.float32)

    c0 = c00 * (1.0 - dx) + c10 * dx
    c1 = c01 * (1.0 - dx) + c11 * dx
    return c0 * (1.0 - dy) + c1 * dy


def extract_canonical_appearance(
    records: Sequence[CanonicalGaussianRecord],
    anchor_image_rgb: np.ndarray,
) -> List[CanonicalGaussianRecord]:
    updated: List[CanonicalGaussianRecord] = []
    height, width = anchor_image_rgb.shape[:2]
    for record in records:
        color = np.zeros((3,), dtype=np.float32)
        if record.canonical_visible and record.canonical_uv is not None:
            u, v = float(record.canonical_uv[0]), float(record.canonical_uv[1])
            if 0.0 <= u < width and 0.0 <= v < height:
                color = bilinear_sample_rgb(anchor_image_rgb, u=u, v=v)
        payload = asdict(record)
        payload["canonical_color"] = color.astype(np.float32).tolist()
        updated.append(CanonicalGaussianRecord(**payload))
    return updated
def _draw_disk_weighted(
    accum: np.ndarray,
    weight_sum: np.ndarray,
    x: float,
    y: float,
    color: np.ndarray,
    radius: int,
    alpha_accum: Optional[np.ndarray] = None,
    opacity: float = 1.0,
) -> None:
    height, width = weight_sum.shape
    cx = int(round(x))
    cy = int(round(y))
    x0 = max(0, cx - radius)
    x1 = min(width - 1, cx + radius)
    y0 = max(0, cy - radius)
    y1 = min(height - 1, cy + radius)
    for yy in range(y0, y1 + 1):
        for xx in range(x0, x1 + 1):
            dx = float(xx - x)
            dy = float(yy - y)
            dist = float(np.sqrt(dx * dx + dy * dy))
            if dist > float(radius):
                continue
            weight = (1.0 / (1.0 + dist)) * float(opacity)
            accum[yy, xx] += color * weight
            weight_sum[yy, xx] += weight
            if alpha_accum is not None:
                alpha_accum[yy, xx] = max(alpha_accum[yy, xx], min(1.0, weight))


def _draw_projected_splat_weighted(
    accum: np.ndarray,
    weight_sum: np.ndarray,
    x: float,
    y: float,
    color: np.ndarray,
    radius_px: float,
    conic: Sequence[float],
    opacity: float = 1.0,
    alpha_accum: Optional[np.ndarray] = None,
) -> None:
    height, width = weight_sum.shape
    radius = max(1, int(np.ceil(float(radius_px))))
    cx = int(round(x))
    cy = int(round(y))
    x0 = max(0, cx - radius)
    x1 = min(width - 1, cx + radius)
    y0 = max(0, cy - radius)
    y1 = min(height - 1, cy + radius)

    a, b, c = [float(v) for v in conic]
    opacity = float(np.clip(opacity, 0.0, 1.0))
    for yy in range(y0, y1 + 1):
        for xx in range(x0, x1 + 1):
            dx = float(xx - x)
            dy = float(yy - y)
            quad = a * dx * dx + 2.0 * b * dx * dy + c * dy * dy
            if quad < 0.0:
                continue
            weight = float(np.exp(-0.5 * quad)) * opacity
            if weight <= 1e-4:
                continue
            accum[yy, xx] += color * weight
            weight_sum[yy, xx] += weight
            if alpha_accum is not None:
                alpha_accum[yy, xx] = max(alpha_accum[yy, xx], min(1.0, weight))


def _draw_record_weighted(
    accum: np.ndarray,
    weight_sum: np.ndarray,
    x: float,
    y: float,
    color: np.ndarray,
    record: CanonicalGaussianRecord,
    fallback_radius: int,
    alpha_accum: Optional[np.ndarray] = None,
) -> None:
    if (
        record.canonical_radius_px is not None
        and record.canonical_conic is not None
        and len(record.canonical_conic) == 3
    ):
        _draw_projected_splat_weighted(
            accum=accum,
            weight_sum=weight_sum,
            x=x,
            y=y,
            color=color,
            radius_px=float(record.canonical_radius_px),
            conic=record.canonical_conic,
            opacity=1.0 if record.canonical_opacity is None else float(record.canonical_opacity),
            alpha_accum=alpha_accum,
        )
        return

    _draw_disk_weighted(
        accum=accum,
        weight_sum=weight_sum,
        x=x,
        y=y,
        color=color,
        radius=int(fallback_radius),
        alpha_accum=alpha_accum,
    )
