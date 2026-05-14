from typing import Iterable, List, Sequence, Tuple

import numpy as np

from src.face.types import GaussianVoteStats, ProjectedGaussian


def _local_mask_overlap(face_mask: np.ndarray, x: float, y: float, radius: int) -> float:
    height, width = face_mask.shape[:2]
    cx = int(round(x))
    cy = int(round(y))
    if radius <= 0:
        cx = min(max(cx, 0), width - 1)
        cy = min(max(cy, 0), height - 1)
        return float(face_mask[cy, cx] > 0)

    covered = 0
    total = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if (dx * dx + dy * dy) > (radius * radius):
                continue
            xx = cx + dx
            yy = cy + dy
            if 0 <= xx < width and 0 <= yy < height:
                total += 1
                if face_mask[yy, xx] > 0:
                    covered += 1
    return float(covered / total) if total > 0 else 0.0


def face_hit_ids_from_projections(
    projections: Sequence[ProjectedGaussian],
    face_mask: np.ndarray,
    hit_radius: int = 2,
    min_mask_coverage: float = 0.15,
) -> Tuple[List[int], List[int]]:
    visible_ids: List[int] = []
    face_ids: List[int] = []

    for projection in projections:
        if not (projection.in_frame and projection.positive_depth and projection.depth_consistent):
            continue
        visible_ids.append(projection.gaussian_id)
        coverage = _local_mask_overlap(
            face_mask,
            x=float(projection.pixel_xy[0]),
            y=float(projection.pixel_xy[1]),
            radius=int(hit_radius),
        )
        if coverage >= float(min_mask_coverage):
            face_ids.append(projection.gaussian_id)

    return visible_ids, face_ids


def accumulate_gaussian_votes(
    num_gaussians: int,
    visible_ids_per_view: Iterable[Sequence[int]],
    face_ids_per_view: Iterable[Sequence[int]],
    min_gaussian_votes: int = 2,
    min_face_ratio: float = 0.4,
) -> Tuple[List[int], List[GaussianVoteStats]]:
    visible_hits = np.zeros(num_gaussians, dtype=np.int32)
    face_hits = np.zeros(num_gaussians, dtype=np.int32)

    for gaussian_ids in visible_ids_per_view:
        if gaussian_ids:
            visible_hits[np.asarray(gaussian_ids, dtype=np.int64)] += 1

    for gaussian_ids in face_ids_per_view:
        if gaussian_ids:
            face_hits[np.asarray(gaussian_ids, dtype=np.int64)] += 1

    ratios = np.zeros(num_gaussians, dtype=np.float32)
    nonzero_mask = visible_hits > 0
    ratios[nonzero_mask] = face_hits[nonzero_mask] / visible_hits[nonzero_mask]
    selected_mask = (face_hits >= int(min_gaussian_votes)) & (ratios >= float(min_face_ratio))

    selected_ids = np.flatnonzero(selected_mask).astype(int).tolist()
    selected_stats = [
        GaussianVoteStats(
            gaussian_id=int(idx),
            face_hits=int(face_hits[idx]),
            visible_hits=int(visible_hits[idx]),
            face_ratio=float(ratios[idx]),
            selected=True,
        )
        for idx in selected_ids
    ]
    return selected_ids, selected_stats

