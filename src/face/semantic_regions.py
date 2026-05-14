from __future__ import annotations
"""Per-Gaussian region membership via barycentric UV lookup.

This module used to host the landmark-heuristic and FLAME-topology mask
pipelines. Those were replaced by the mesh-native editability pipeline
(`flame_part_atlas` + `editability` + `canonical_editability/`). The only
thing preserved here is `attach_region_membership`, which samples each
region's editability float map at the exact on-surface UV of every
Gaussian (via the stored mesh face + barycentric coordinates).
"""

from dataclasses import asdict
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from src.face.mesh_proxy import FaceSurfaceProxy, uv_to_canvas_coords
from src.face.types import CanonicalGaussianRecord


def _bilinear_sample(image: np.ndarray, x: float, y: float) -> float:
    h, w = image.shape[:2]
    if x < 0.0 or y < 0.0 or x >= w - 1.0 or y >= h - 1.0:
        xi = int(np.clip(round(x), 0, w - 1))
        yi = int(np.clip(round(y), 0, h - 1))
        return float(image[yi, xi])
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1
    wx = x - x0
    wy = y - y0
    v00 = float(image[y0, x0])
    v01 = float(image[y0, x1])
    v10 = float(image[y1, x0])
    v11 = float(image[y1, x1])
    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    return top * (1.0 - wy) + bot * wy


def attach_region_membership(
    records: Sequence[CanonicalGaussianRecord],
    editability: Mapping[str, np.ndarray],
    proxy: Optional[FaceSurfaceProxy] = None,
    texture_shape: Optional[Sequence[int]] = None,
) -> List[CanonicalGaussianRecord]:
    """Return records with `region_membership[name] = editability[name](uv)`.

    When the Gaussian has a stored `mesh_face_index` + `mesh_barycentric`
    pair, we compute the exact UV by barycentric combination over
    `proxy.faces_uv` (this is the preferred path and is seam-safe). As a
    fallback, we use `record.canonical_uv` directly.
    """
    if not editability:
        return [record for record in records]

    first_map = next(iter(editability.values()))
    height, width = first_map.shape[:2]
    if texture_shape is None:
        texture_shape = (height, width)

    uv_canvas = None
    if proxy is not None:
        uv_canvas = uv_to_canvas_coords(proxy.uv_coords, texture_shape)

    updated: List[CanonicalGaussianRecord] = []
    for record in records:
        payload = asdict(record)
        membership: Dict[str, float] = {}

        sample_xy = None
        if (
            proxy is not None
            and uv_canvas is not None
            and record.mesh_face_index is not None
            and record.mesh_barycentric is not None
        ):
            tri_uv = uv_canvas[proxy.faces_uv[int(record.mesh_face_index)]]
            bary = np.asarray(record.mesh_barycentric, dtype=np.float32).reshape(-1)
            if bary.shape[0] == 3:
                sample_xy = bary @ tri_uv.astype(np.float32)

        if sample_xy is None and record.canonical_visible and record.canonical_uv is not None:
            sample_xy = np.asarray(record.canonical_uv, dtype=np.float32)

        if sample_xy is not None:
            for name, edit_map in editability.items():
                membership[name] = round(
                    float(_bilinear_sample(edit_map.astype(np.float32), float(sample_xy[0]), float(sample_xy[1]))),
                    6,
                )

        payload["region_membership"] = membership
        updated.append(CanonicalGaussianRecord(**payload))
    return updated
