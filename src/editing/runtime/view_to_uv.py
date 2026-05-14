"""Back-project a view-space RGB delta into the canonical UV via barycentric splatting.

This is the geometric core of the anchor-view diffusion pipeline. The
diffusion model edits a 2D rendered view; the edit must then be
"unwound" into the canonical UV so the same edit can be applied to every
Gaussian regardless of which anchor view sees it.

For each visible-face pixel ``(px, py)`` in the rendered view, with
barycentric coordinates ``b`` over its triangle::

    canonical_uv_at_pixel = b @ proxy.uv_coords[proxy.faces_uv[face_id]]

We splat ``view_delta_rgb[py, px]`` into the canonical UV at that
``canonical_uv_at_pixel`` location. No averaging, no smoothing - this is
a 1:1 first-writer-wins splat. The caller (typically
:func:`anchor_view_diffusion`) is responsible for sequencing across
anchors so two anchors don't both write to the same texel; this module
just reports which texels it touched via the ``uv_coverage`` mask so the
caller can update its owner mask.

The implementation reuses the depth-buffered rasterizer from
:mod:`src.face.mesh_proxy` so the closest-face semantics match what is
seen on screen. Frontality is exposed as an optional floor so callers
that want to drop grazing-angle splats can do so without piling on
post-hoc soft gates.

Relation to prior work
----------------------
The "render -> edit -> back-project" loop pattern is from Instruct-NeRF2NeRF
(Haque et al., ICCV 2023). FaceGS diverges by depositing into the FLAME
canonical UV space and using a single-owner texel assignment instead of
per-iteration in-camera averaging, which removes the soft/waxy appearance
that follows from averaging inconsistent multi-view edits. The barycentric
unwarp itself is standard mesh rasterization, applied here in reverse
(view-space delta -> canonical UV) rather than the usual forward direction.

References (see ``THIRD_PARTY_NOTICES.md``):
- Instruct-NeRF2NeRF (Haque et al., 2023) - iterative edit-and-backproject loop.
- FLAME (Li et al., 2017) - source of the UV layout we deposit into.
- 3D Gaussian Splatting (Kerbl et al., 2023) - rendering model on the
  forward path.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from src.face.mesh_proxy import (
    FaceSurfaceProxy,
    _barycentric_points,
    _rasterize_visible_faces,
    uv_to_canvas_coords,
)


def project_view_delta_to_uv(
    *,
    camera: Any,
    proxy: FaceSurfaceProxy,
    view_delta_rgb: np.ndarray,
    view_mask: np.ndarray,
    uv_size: Tuple[int, int],
    frontality_floor: float = 0.0,
    splat_filter: str = "nearest",
) -> Tuple[np.ndarray, np.ndarray]:
    """Splat a view-space RGB delta onto the canonical UV.

    Args:
        camera: Nerfstudio camera object the view was rendered through.
        proxy: ``FaceSurfaceProxy`` carrying mesh vertices, UV coords, and
            face/uv triangle index arrays.
        view_delta_rgb: ``[Hv, Wv, 3]`` float32 RGB delta in [-255, 255].
        view_mask: ``[Hv, Wv]`` 0/1 mask telling us which view pixels
            participate. Texels under unmasked pixels are not written.
        uv_size: ``(Hu, Wu)`` of the canonical UV canvas to splat into.
        frontality_floor: faces with frontality below this value are
            skipped. Defaults to 0.0 (no floor) so the caller controls
            policy. The reasonable diagnostic value is 0.15-0.25.
        splat_filter: ``"nearest"`` preserves the historical first-writer
            texel assignment. ``"bilinear"`` keeps the same single-owner
            view policy but anti-aliases each view pixel over its four
            neighbouring UV texels before cross-anchor deposition.

    Returns:
        Tuple of:
          * ``uv_delta_rgb``  - ``[Hu, Wu, 3]`` float32 in [-255, 255].
            Texels that were not written by this view are zero.
          * ``uv_coverage``   - ``[Hu, Wu]`` bool, True at texels this
            call wrote to.
    """
    if view_delta_rgb.ndim != 3 or view_delta_rgb.shape[-1] != 3:
        raise ValueError(
            f"view_delta_rgb must be HxWx3, got shape {view_delta_rgb.shape}."
        )
    if view_mask.shape != view_delta_rgb.shape[:2]:
        raise ValueError(
            f"view_mask shape {view_mask.shape} does not match view_delta_rgb "
            f"{view_delta_rgb.shape[:2]}."
        )
    Hv, Wv = view_delta_rgb.shape[:2]
    Hu, Wu = int(uv_size[0]), int(uv_size[1])

    raster = _rasterize_visible_faces(proxy, camera, image_shape=(Hv, Wv))
    visible_face_ids = raster["visible_face_ids"]
    projected_faces = raster["projected_faces"]
    face_frontality = raster["face_frontality"]

    uv_canvas_per_uv = uv_to_canvas_coords(proxy.uv_coords, (Hu, Wu))
    face_uv_canvas = uv_canvas_per_uv[proxy.faces_uv]

    if splat_filter not in {"nearest", "bilinear"}:
        raise ValueError(
            f"splat_filter must be 'nearest' or 'bilinear'; got {splat_filter!r}."
        )

    uv_delta = np.zeros((Hu, Wu, 3), dtype=np.float32)
    uv_coverage = np.zeros((Hu, Wu), dtype=bool)
    if splat_filter == "bilinear":
        accum_delta = np.zeros((Hu, Wu, 3), dtype=np.float32)
        accum_weight = np.zeros((Hu, Wu), dtype=np.float32)

    view_mask_bool = view_mask > 0

    eligible = view_mask_bool & (visible_face_ids >= 0)
    if not np.any(eligible):
        return uv_delta, uv_coverage

    eligible_face_ids = visible_face_ids[eligible]
    unique_faces = np.unique(eligible_face_ids)

    for face_index in unique_faces:
        if frontality_floor > 0.0 and float(face_frontality[face_index]) < float(frontality_floor):
            continue

        face_pixel_mask = eligible & (visible_face_ids == int(face_index))
        ys, xs = np.where(face_pixel_mask)
        if xs.size == 0:
            continue

        points = np.stack(
            [xs.astype(np.float32) + 0.5, ys.astype(np.float32) + 0.5],
            axis=1,
        )
        tri_pixels = projected_faces[int(face_index)].astype(np.float32)
        bary = _barycentric_points(points, tri_pixels)
        if bary is None or bary.shape[0] == 0:
            continue

        tri_uv_canvas = face_uv_canvas[int(face_index)].astype(np.float32)
        uv_xy = bary @ tri_uv_canvas
        delta_values = view_delta_rgb[ys, xs].astype(np.float32)
        if splat_filter == "bilinear":
            _accumulate_bilinear_uv(
                accum_delta=accum_delta,
                accum_weight=accum_weight,
                uv_xy=uv_xy,
                delta_values=delta_values,
                width=Wu,
                height=Hu,
            )
            continue

        uv_x = np.clip(np.round(uv_xy[:, 0]).astype(np.int64), 0, Wu - 1)
        uv_y = np.clip(np.round(uv_xy[:, 1]).astype(np.int64), 0, Hu - 1)

        # Single-owner sequential within this view: collapse duplicate
        # (uv_y, uv_x) writes to the first one we see. ``np.unique`` with
        # ``return_index=True`` over the linearised UV index gives exactly
        # the first-writer-wins semantic.
        flat_uv = uv_y * Wu + uv_x
        _, first_idx = np.unique(flat_uv, return_index=True)
        first_idx_sorted = np.sort(first_idx)
        sel_uv_y = uv_y[first_idx_sorted]
        sel_uv_x = uv_x[first_idx_sorted]
        sel_delta = delta_values[first_idx_sorted]

        # Skip texels another (earlier-priority) face within THIS view
        # already wrote to. The caller handles sequencing across views
        # via its owner mask.
        unwritten = ~uv_coverage[sel_uv_y, sel_uv_x]
        if not np.any(unwritten):
            continue
        sel_uv_y = sel_uv_y[unwritten]
        sel_uv_x = sel_uv_x[unwritten]
        sel_delta = sel_delta[unwritten]

        uv_delta[sel_uv_y, sel_uv_x] = sel_delta
        uv_coverage[sel_uv_y, sel_uv_x] = True

    if splat_filter == "bilinear":
        uv_coverage = accum_weight > 1e-8
        uv_delta[uv_coverage] = (
            accum_delta[uv_coverage] / accum_weight[uv_coverage, None]
        )

    return uv_delta, uv_coverage


def _accumulate_bilinear_uv(
    *,
    accum_delta: np.ndarray,
    accum_weight: np.ndarray,
    uv_xy: np.ndarray,
    delta_values: np.ndarray,
    width: int,
    height: int,
) -> None:
    """Accumulate one owner view's deltas with bilinear UV anti-aliasing."""
    if uv_xy.size == 0:
        return
    x = np.clip(uv_xy[:, 0].astype(np.float32), 0.0, float(width - 1))
    y = np.clip(uv_xy[:, 1].astype(np.float32), 0.0, float(height - 1))
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, width - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    wx = x - x0.astype(np.float32)
    wy = y - y0.astype(np.float32)
    for xx, yy, ww in (
        (x0, y0, (1.0 - wx) * (1.0 - wy)),
        (x1, y0, wx * (1.0 - wy)),
        (x0, y1, (1.0 - wx) * wy),
        (x1, y1, wx * wy),
    ):
        valid = ww > 1e-8
        if not np.any(valid):
            continue
        np.add.at(accum_delta, (yy[valid], xx[valid]), delta_values[valid] * ww[valid, None])
        np.add.at(accum_weight, (yy[valid], xx[valid]), ww[valid])


def project_canonical_mask_to_view(
    *,
    camera: Any,
    proxy: FaceSurfaceProxy,
    canonical_mask: np.ndarray,
    view_shape: Tuple[int, int],
    frontality_floor: float = 0.0,
) -> np.ndarray:
    """Forward-project a canonical UV mask onto a rendered view.

    Used by :func:`anchor_view_diffusion` to compute the view-space inpaint
    mask: it tells the diffusion model which view pixels correspond to the
    canonical region we are authorised to edit. Output is ``[Hv, Wv]``
    float32 in {0.0, 1.0}.
    """
    if canonical_mask.ndim != 2:
        raise ValueError(f"canonical_mask must be 2D; got shape {canonical_mask.shape}.")
    Hv, Wv = int(view_shape[0]), int(view_shape[1])
    Hu, Wu = canonical_mask.shape

    raster = _rasterize_visible_faces(proxy, camera, image_shape=(Hv, Wv))
    visible_face_ids = raster["visible_face_ids"]
    projected_faces = raster["projected_faces"]
    face_frontality = raster["face_frontality"]

    uv_canvas_per_uv = uv_to_canvas_coords(proxy.uv_coords, (Hu, Wu))
    face_uv_canvas = uv_canvas_per_uv[proxy.faces_uv]

    out = np.zeros((Hv, Wv), dtype=np.float32)
    valid = visible_face_ids >= 0
    if not np.any(valid):
        return out

    valid_ids = np.unique(visible_face_ids[valid])
    canonical_mask_bool = canonical_mask > 0.5

    for face_index in valid_ids:
        if frontality_floor > 0.0 and float(face_frontality[face_index]) < float(frontality_floor):
            continue
        face_pixel_mask = valid & (visible_face_ids == int(face_index))
        ys, xs = np.where(face_pixel_mask)
        if xs.size == 0:
            continue
        points = np.stack(
            [xs.astype(np.float32) + 0.5, ys.astype(np.float32) + 0.5],
            axis=1,
        )
        tri_pixels = projected_faces[int(face_index)].astype(np.float32)
        bary = _barycentric_points(points, tri_pixels)
        if bary is None or bary.shape[0] == 0:
            continue
        tri_uv_canvas = face_uv_canvas[int(face_index)].astype(np.float32)
        uv_xy = bary @ tri_uv_canvas
        uv_x = np.clip(np.round(uv_xy[:, 0]).astype(np.int64), 0, Wu - 1)
        uv_y = np.clip(np.round(uv_xy[:, 1]).astype(np.int64), 0, Hu - 1)
        hits = canonical_mask_bool[uv_y, uv_x]
        if not np.any(hits):
            continue
        out[ys[hits], xs[hits]] = 1.0

    return out
