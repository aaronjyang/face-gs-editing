from __future__ import annotations
"""UV-island utilities for seam-aware morphology."""

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class UvIslandMap:
    island_index: np.ndarray    # [H, W] int32. -1 outside coverage.
    num_islands: int
    seam_band: np.ndarray       # [H, W] float32 in [0, 1], 1 near seams/coverage boundary.


def compute_uv_islands(face_index_map: np.ndarray, seam_radius: int = 3) -> UvIslandMap:
    coverage = (face_index_map >= 0).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(coverage, connectivity=8)
    island_index = np.where(coverage > 0, labels, -1).astype(np.int32)
    num_islands = int(max(num_labels - 1, 0))

    if seam_radius <= 0:
        seam_band = np.zeros_like(coverage, dtype=np.float32)
    else:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * seam_radius + 1, 2 * seam_radius + 1))
        dilated = cv2.dilate(coverage, kernel)
        eroded = cv2.erode(coverage, kernel)
        boundary = (dilated & ~eroded).astype(np.float32)
        seam_band = cv2.GaussianBlur(boundary, (0, 0), sigmaX=max(seam_radius * 0.5, 1.0))
        seam_band = np.clip(seam_band / max(seam_band.max(), 1e-6), 0.0, 1.0).astype(np.float32)

    return UvIslandMap(island_index=island_index, num_islands=num_islands, seam_band=seam_band)


def _structuring_element(radius: int) -> np.ndarray:
    r = max(int(radius), 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate_in_islands(mask: np.ndarray, radius: int, islands: UvIslandMap) -> np.ndarray:
    """Dilate `mask` but never bleed across island boundaries."""
    if mask.dtype != np.float32:
        mask = mask.astype(np.float32)
    kernel = _structuring_element(radius)
    out = np.zeros_like(mask)
    for island_id in range(1, islands.num_islands + 1):
        island = islands.island_index == island_id
        if not np.any(island):
            continue
        local = np.where(island, mask, 0.0).astype(np.float32)
        dilated = cv2.dilate(local, kernel)
        out = np.where(island, np.maximum(out, dilated), out)
    return out.astype(np.float32)


def erode_in_islands(mask: np.ndarray, radius: int, islands: UvIslandMap) -> np.ndarray:
    """Erode `mask` without leaking across island seams.

    Pixels outside the island are treated as 1 so the island boundary does
    not itself erode the mask."""
    if mask.dtype != np.float32:
        mask = mask.astype(np.float32)
    kernel = _structuring_element(radius)
    out = np.zeros_like(mask)
    for island_id in range(1, islands.num_islands + 1):
        island = islands.island_index == island_id
        if not np.any(island):
            continue
        padded = np.where(island, mask, 1.0).astype(np.float32)
        eroded = cv2.erode(padded, kernel)
        out = np.where(island, eroded, out)
    return out.astype(np.float32)


def distance_to_island_boundary(islands: UvIslandMap) -> np.ndarray:
    """For each covered texel, Euclidean distance in pixels to the nearest
    boundary of its own island."""
    out = np.zeros(islands.island_index.shape, dtype=np.float32)
    for island_id in range(1, islands.num_islands + 1):
        island = (islands.island_index == island_id).astype(np.uint8)
        if not island.any():
            continue
        dist = cv2.distanceTransform(island, cv2.DIST_L2, 3)
        out = np.where(island > 0, dist, out)
    return out


def smooth_within_islands(
    values: np.ndarray,
    sigma_pixels: float,
    islands: UvIslandMap,
) -> np.ndarray:
    """Gaussian blur that respects island boundaries (normalized per-island)."""
    if sigma_pixels <= 0.0:
        return values.astype(np.float32, copy=True)
    out = np.zeros_like(values, dtype=np.float32)
    for island_id in range(1, islands.num_islands + 1):
        mask = (islands.island_index == island_id).astype(np.float32)
        if not mask.any():
            continue
        blurred_values = cv2.GaussianBlur(values * mask, (0, 0), sigmaX=float(sigma_pixels))
        blurred_weights = cv2.GaussianBlur(mask, (0, 0), sigmaX=float(sigma_pixels))
        safe = blurred_weights > 1e-6
        result = np.zeros_like(values, dtype=np.float32)
        result[safe] = blurred_values[safe] / blurred_weights[safe]
        out = np.where(mask > 0.5, result, out)
    return out.astype(np.float32)
