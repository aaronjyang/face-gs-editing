from __future__ import annotations
"""Mesh-backed canonical UV helpers for FaceGS.

This module is intended to consume subject-aligned UV meshes produced by an
external head-tracking pipeline. The recommended proxy for FaceGS is a
whole-head UV mesh aligned to the trained scene frame. The recommended mesh
source for FaceGS is VHAP (Qian, 2024), which itself is built on top of the
FLAME parametric head model (Li et al., 2017).

The seam-aware UV grouping and transfer logic here is an original FaceGS
implementation. It was informed by public descriptions of seam handling in
Topo4D, but no VHAP or Topo4D source files are vendored into this repository.

References (see ``THIRD_PARTY_NOTICES.md``):
- FLAME (Li et al., SIGGRAPH Asia 2017) - parametric head model and UV layout.
- VHAP (Qian, 2024) - recommended head tracker / source of the per-frame mesh.
- Topo4D (Li et al., 2024) - design influence on seam handling, not vendored.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.face.canonical import _safe_normalize, _view_key
from src.face.projection import _scalar_from_attr, camera_to_world_matrix, project_world_points
from src.face.types import CanonicalAnchor, CanonicalGaussianRecord

UV_FACE_MIN_SUPPORT_PIXELS = 6
UV_FACE_SCORE_FLOOR = 0.05
UV_FACE_FALLBACK_VIEWS = 3
UV_FACE_ANCHOR_BONUS = 1.35
UV_SUPPORT_FADE_PX = 24.0
UV_RELIABLE_MARGIN_FLOOR = 0.12
UV_RELIABLE_SUPPORT_RATIO = 0.30
UV_RELIABLE_FRONTALITY = 0.20
UV_FACE_SMOOTHING_STRENGTH = 0.35
UV_FACE_SMOOTHING_ITERS = 3
UV_LABEL_OPTIMIZATION_ITERS = 6
UV_LABEL_SMOOTHNESS_WEIGHT = 0.18
UV_LABEL_STICKINESS_WEIGHT = 0.04
UV_LABEL_MAX_CANDIDATES = 4
UV_BOUNDARY_FEATHER_PX = 6.0
UV_BOUNDARY_BLEND_STRENGTH = 0.75
UV_BOUNDARY_MIN_ALT_RATIO = 0.55


@dataclass(frozen=True)
class FaceSurfaceProxy:
    mesh_path: Path
    vertices_xyz: np.ndarray
    uv_coords: np.ndarray
    faces_vertex: np.ndarray
    faces_uv: np.ndarray
    vertex_to_face_indices: Tuple[Tuple[int, ...], ...]
    vertex_to_uv_indices: Tuple[Tuple[int, ...], ...]
    face_neighbors: Tuple[Tuple[int, ...], ...]
    seam_groups: Tuple[Tuple[int, ...], ...]


@dataclass(frozen=True)
class UVTextureViewSource:
    view_key: str
    camera_id: Optional[str]
    image_idx: int
    image_rgb: np.ndarray
    projected_faces: np.ndarray
    visible_face_ids: np.ndarray
    face_frontality: np.ndarray
    visible_face_pixels: np.ndarray
    support_face_pixels: np.ndarray
    support_face_reliability: np.ndarray
    projected_face_area: np.ndarray
    base_weight: float
    anchor_bonus: float


def _parse_obj_vertex(token: str) -> Tuple[int, Optional[int]]:
    parts = token.split("/")
    if len(parts) < 2:
        raise ValueError("OBJ mesh must provide UV coordinates for each face corner.")
    vertex_index = int(parts[0]) - 1
    uv_index = int(parts[1]) - 1 if parts[1] else None
    return vertex_index, uv_index


def _triangulate_face_indices(vertex_indices: Sequence[int], uv_indices: Sequence[int]) -> Iterable[Tuple[List[int], List[int]]]:
    if len(vertex_indices) != len(uv_indices):
        raise ValueError("Vertex and UV index counts must match.")
    if len(vertex_indices) < 3:
        return
    for idx in range(1, len(vertex_indices) - 1):
        yield (
            [int(vertex_indices[0]), int(vertex_indices[idx]), int(vertex_indices[idx + 1])],
            [int(uv_indices[0]), int(uv_indices[idx]), int(uv_indices[idx + 1])],
        )


def _load_obj_surface_proxy(mesh_path: Path) -> FaceSurfaceProxy:
    vertices: List[List[float]] = []
    uvs: List[List[float]] = []
    faces_vertex: List[List[int]] = []
    faces_uv: List[List[int]] = []

    with mesh_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("v "):
                parts = line.split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                continue
            if line.startswith("vt "):
                parts = line.split()
                uvs.append([float(parts[1]), float(parts[2])])
                continue
            if line.startswith("f "):
                tokens = [token for token in line.split()[1:] if token]
                vertex_indices: List[int] = []
                uv_indices: List[int] = []
                for token in tokens:
                    vid, uvid = _parse_obj_vertex(token)
                    if uvid is None:
                        raise ValueError("OBJ mesh must include UVs for every face corner.")
                    vertex_indices.append(vid)
                    uv_indices.append(uvid)
                for tri_vertex, tri_uv in _triangulate_face_indices(vertex_indices, uv_indices):
                    faces_vertex.append(tri_vertex)
                    faces_uv.append(tri_uv)

    if not vertices or not uvs or not faces_vertex:
        raise ValueError(f"Mesh '{mesh_path}' does not contain vertices, UVs, and triangulated faces.")

    vertices_np = np.asarray(vertices, dtype=np.float32)
    uvs_np = np.asarray(uvs, dtype=np.float32)
    faces_vertex_np = np.asarray(faces_vertex, dtype=np.int32)
    faces_uv_np = np.asarray(faces_uv, dtype=np.int32)

    vertex_to_faces: List[List[int]] = [[] for _ in range(vertices_np.shape[0])]
    vertex_to_uvs: List[set[int]] = [set() for _ in range(vertices_np.shape[0])]
    face_neighbors: List[set[int]] = [set() for _ in range(faces_vertex_np.shape[0])]
    edge_to_faces: Dict[Tuple[int, int], List[int]] = {}
    for face_index, (tri_vertices, tri_uvs) in enumerate(zip(faces_vertex_np, faces_uv_np)):
        for vid, uvid in zip(tri_vertices, tri_uvs):
            vertex_to_faces[int(vid)].append(int(face_index))
            vertex_to_uvs[int(vid)].add(int(uvid))
        edges = (
            (int(tri_vertices[0]), int(tri_vertices[1])),
            (int(tri_vertices[1]), int(tri_vertices[2])),
            (int(tri_vertices[2]), int(tri_vertices[0])),
        )
        for edge in edges:
            edge_to_faces.setdefault(tuple(sorted(edge)), []).append(int(face_index))

    for face_indices in edge_to_faces.values():
        if len(face_indices) < 2:
            continue
        for face_index in face_indices:
            face_neighbors[face_index].update(other for other in face_indices if other != face_index)

    seam_groups = tuple(tuple(sorted(list(indices))) for indices in vertex_to_uvs if len(indices) > 1)
    return FaceSurfaceProxy(
        mesh_path=mesh_path,
        vertices_xyz=vertices_np,
        uv_coords=uvs_np,
        faces_vertex=faces_vertex_np,
        faces_uv=faces_uv_np,
        vertex_to_face_indices=tuple(tuple(indices) for indices in vertex_to_faces),
        vertex_to_uv_indices=tuple(tuple(sorted(list(indices))) for indices in vertex_to_uvs),
        face_neighbors=tuple(tuple(sorted(list(indices))) for indices in face_neighbors),
        seam_groups=seam_groups,
    )


def load_face_surface_proxy(mesh_path: Path | str) -> FaceSurfaceProxy:
    path = Path(mesh_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Tracked head/face surface proxy mesh does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix == ".obj":
        return _load_obj_surface_proxy(path)
    raise ValueError(
        f"Unsupported mesh format '{suffix}'. Provide an OBJ tracked head mesh with UV coordinates."
    )


def serialize_face_surface_proxy(proxy: FaceSurfaceProxy) -> Dict[str, Any]:
    return {
        "mesh_path": str(proxy.mesh_path),
        "num_vertices": int(proxy.vertices_xyz.shape[0]),
        "num_uvs": int(proxy.uv_coords.shape[0]),
        "num_faces": int(proxy.faces_vertex.shape[0]),
        "num_faces_with_neighbors": int(sum(1 for neighbors in proxy.face_neighbors if neighbors)),
        "num_seam_groups": int(len(proxy.seam_groups)),
    }


def _triangle_bbox(triangle: np.ndarray, width: int, height: int) -> Tuple[int, int, int, int]:
    x0 = max(0, int(np.floor(np.min(triangle[:, 0]))))
    y0 = max(0, int(np.floor(np.min(triangle[:, 1]))))
    x1 = min(width, int(np.ceil(np.max(triangle[:, 0]))) + 1)
    y1 = min(height, int(np.ceil(np.max(triangle[:, 1]))) + 1)
    return x0, y0, x1, y1


def _triangle_mask(shape: Tuple[int, int], triangle: np.ndarray) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(triangle).astype(np.int32), 255)
    return mask


def _triangle_area_2d(triangle: np.ndarray) -> float:
    if triangle.shape != (3, 2):
        return 0.0
    return float(
        abs(
            triangle[0, 0] * (triangle[1, 1] - triangle[2, 1])
            + triangle[1, 0] * (triangle[2, 1] - triangle[0, 1])
            + triangle[2, 0] * (triangle[0, 1] - triangle[1, 1])
        )
        * 0.5
    )


def _barycentric_coordinates(point: np.ndarray, triangle: np.ndarray) -> Optional[np.ndarray]:
    a, b, c = triangle
    matrix = np.asarray(
        [[a[0] - c[0], b[0] - c[0]], [a[1] - c[1], b[1] - c[1]]],
        dtype=np.float32,
    )
    rhs = np.asarray([point[0] - c[0], point[1] - c[1]], dtype=np.float32)
    det = float(np.linalg.det(matrix))
    if abs(det) < 1e-8:
        return None
    weights = np.linalg.solve(matrix, rhs)
    bary = np.asarray([float(weights[0]), float(weights[1]), 1.0 - float(weights[0]) - float(weights[1])], dtype=np.float32)
    if float(np.min(bary)) < -1e-4:
        return None
    return bary


def _closest_point_barycentric(point: np.ndarray, triangle: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a, b, c = triangle
    ab = b - a
    ac = c - a
    ap = point - a

    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, np.asarray([1.0, 0.0, 0.0], dtype=np.float32)

    bp = point - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, np.asarray([0.0, 1.0, 0.0], dtype=np.float32)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(d1 - d3, 1e-8)
        return a + v * ab, np.asarray([1.0 - v, v, 0.0], dtype=np.float32)

    cp = point - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c, np.asarray([0.0, 0.0, 1.0], dtype=np.float32)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / max(d2 - d6, 1e-8)
        return a + w * ac, np.asarray([1.0, 0.0, 0.0], dtype=np.float32) * (1.0 - w) + np.asarray([0.0, 0.0, 1.0], dtype=np.float32) * w

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-8)
        return b + w * (c - b), np.asarray([0.0, 1.0 - w, w], dtype=np.float32)

    denom = 1.0 / max(va + vb + vc, 1e-8)
    v = vb * denom
    w = vc * denom
    bary = np.asarray([1.0 - v - w, v, w], dtype=np.float32)
    return a + ab * bary[1] + ac * bary[2], bary


def _vertex_k_nearest(vertices: np.ndarray, points: np.ndarray, k: int = 6) -> np.ndarray:
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(vertices.astype(np.float64))
        _, indices = tree.query(points.astype(np.float64), k=min(k, vertices.shape[0]))
        if indices.ndim == 1:
            indices = indices[:, None]
        return np.asarray(indices, dtype=np.int32)
    except Exception:
        nearest: List[np.ndarray] = []
        for point in points:
            dists = np.sum((vertices - point[None, :]) ** 2, axis=1)
            nearest.append(np.argsort(dists)[: min(k, vertices.shape[0])].astype(np.int32))
        return np.stack(nearest, axis=0)


def face_proxy_view_weight(face_views: Sequence[Dict[str, Any]], index: int) -> float:
    max_face_pixels = max(float(v.get("face_pixel_count", 0.0)) for v in face_views)
    max_conf = max(float(v.get("face_confidence", 0.0)) for v in face_views)
    max_hits = max(float(v.get("gaussian_face_hits", 0.0)) for v in face_views)
    fv = face_views[index]
    return (
        0.5 * _safe_normalize(float(fv.get("face_pixel_count", 0.0)), max_face_pixels)
        + 0.3 * _safe_normalize(float(fv.get("face_confidence", 0.0)), max_conf)
        + 0.2 * _safe_normalize(float(fv.get("gaussian_face_hits", 0.0)), max_hits)
    )


def _support_reliability_map(support_mask: Optional[np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
    if support_mask is None:
        return np.ones(shape, dtype=np.float32)

    support = (support_mask > 0).astype(np.uint8)
    if not np.any(support > 0):
        return np.zeros(shape, dtype=np.float32)

    distance = cv2.distanceTransform(support, cv2.DIST_L2, 3)
    return np.clip(distance / max(UV_SUPPORT_FADE_PX, 1.0), 0.0, 1.0).astype(np.float32)


def _camera_center_world(camera: Any) -> np.ndarray:
    return camera_to_world_matrix(camera)[:3, 3].astype(np.float32)


def _barycentric_points(points_xy: np.ndarray, triangle: np.ndarray) -> Optional[np.ndarray]:
    if points_xy.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    a, b, c = triangle.astype(np.float32)
    matrix = np.asarray(
        [[a[0] - c[0], b[0] - c[0]], [a[1] - c[1], b[1] - c[1]]],
        dtype=np.float32,
    )
    det = float(np.linalg.det(matrix))
    if abs(det) < 1e-8:
        return None
    inv = np.linalg.inv(matrix).astype(np.float32)
    rel = points_xy.astype(np.float32) - c[None, :]
    weights = rel @ inv.T
    bary = np.concatenate(
        [weights, 1.0 - weights[:, :1] - weights[:, 1:2]],
        axis=1,
    )
    return bary.astype(np.float32)


def _triangle_frontality(
    tri_vertices: np.ndarray,
    camera_center: np.ndarray,
) -> float:
    normal = np.cross(
        tri_vertices[1] - tri_vertices[0],
        tri_vertices[2] - tri_vertices[0],
    ).astype(np.float32)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1e-8:
        return 0.0
    normal = normal / normal_norm
    centroid = np.mean(tri_vertices, axis=0).astype(np.float32)
    view_dir = camera_center - centroid
    view_norm = float(np.linalg.norm(view_dir))
    if view_norm <= 1e-8:
        return 0.0
    view_dir = view_dir / view_norm
    return float(np.dot(normal, view_dir))


def _rasterize_visible_faces(
    proxy: FaceSurfaceProxy,
    camera: Any,
    image_shape: Sequence[int],
    support_mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    projected_vertices, depths, _ = project_proxy_vertices(camera, proxy)
    projected_faces = projected_vertices[proxy.faces_vertex].astype(np.float32)
    face_depths = depths[proxy.faces_vertex].astype(np.float32)
    projected_face_area = np.asarray(
        [_triangle_area_2d(tri_pixels) for tri_pixels in projected_faces],
        dtype=np.float32,
    )
    face_vertices = proxy.vertices_xyz[proxy.faces_vertex].astype(np.float32)
    camera_center = _camera_center_world(camera)

    raw_frontality = np.asarray(
        [_triangle_frontality(tri_vertices, camera_center) for tri_vertices in face_vertices],
        dtype=np.float32,
    )
    if int(np.count_nonzero(raw_frontality > 0.0)) < int(np.count_nonzero(raw_frontality <= 0.0)):
        raw_frontality = -raw_frontality
    face_frontality = np.clip(raw_frontality, 0.0, 1.0)

    visible_face_ids = np.full((image_h, image_w), -1, dtype=np.int32)
    depth_map = np.full((image_h, image_w), np.inf, dtype=np.float32)

    for face_index, (tri_pixels, tri_depths) in enumerate(zip(projected_faces, face_depths)):
        if face_frontality[face_index] <= 1e-4 or float(np.min(tri_depths)) <= 0.0:
            continue
        x0, y0, x1, y1 = _triangle_bbox(tri_pixels, image_w, image_h)
        if x1 <= x0 or y1 <= y0:
            continue
        tri_local = tri_pixels - np.asarray([x0, y0], dtype=np.float32)
        tri_mask = _triangle_mask((y1 - y0, x1 - x0), tri_local.astype(np.float32))
        ys_local, xs_local = np.where(tri_mask > 0)
        if xs_local.size == 0:
            continue

        points = np.stack(
            [
                xs_local.astype(np.float32) + float(x0) + 0.5,
                ys_local.astype(np.float32) + float(y0) + 0.5,
            ],
            axis=1,
        )
        bary = _barycentric_points(points, tri_pixels.astype(np.float32))
        if bary is None:
            continue
        inside = np.min(bary, axis=1) >= -1e-4
        if not np.any(inside):
            continue
        xs = xs_local[inside]
        ys = ys_local[inside]
        depth_values = bary[inside] @ tri_depths.astype(np.float32)
        valid_depth = depth_values > 0.0
        if not np.any(valid_depth):
            continue
        xs = xs[valid_depth]
        ys = ys[valid_depth]
        depth_values = depth_values[valid_depth]
        current = depth_map[y0:y1, x0:x1][ys, xs]
        update = depth_values < current
        if not np.any(update):
            continue
        xs = xs[update]
        ys = ys[update]
        depth_values = depth_values[update]
        depth_map[y0:y1, x0:x1][ys, xs] = depth_values
        visible_face_ids[y0:y1, x0:x1][ys, xs] = int(face_index)

    visible_face_pixels = np.zeros((proxy.faces_vertex.shape[0],), dtype=np.int32)
    valid_face_ids = visible_face_ids >= 0
    if np.any(valid_face_ids):
        visible_face_pixels = np.bincount(
            visible_face_ids[valid_face_ids].ravel(),
            minlength=proxy.faces_vertex.shape[0],
        ).astype(np.int32)

    support_face_pixels = np.zeros_like(visible_face_pixels)
    support_face_reliability = np.zeros((proxy.faces_vertex.shape[0],), dtype=np.float32)
    if support_mask is not None:
        support_mask_bool = support_mask > 0
        support_visible = np.logical_and(valid_face_ids, support_mask_bool)
        if np.any(support_visible):
            support_face_pixels = np.bincount(
                visible_face_ids[support_visible].ravel(),
                minlength=proxy.faces_vertex.shape[0],
            ).astype(np.int32)
            support_reliability = _support_reliability_map(support_mask, support_mask.shape[:2])
            support_reliability_sum = np.bincount(
                visible_face_ids[support_visible].ravel(),
                weights=support_reliability[support_visible].astype(np.float32),
                minlength=proxy.faces_vertex.shape[0],
            ).astype(np.float32)
            support_face_reliability = np.divide(
                support_reliability_sum,
                np.maximum(support_face_pixels.astype(np.float32), 1.0),
                out=np.zeros_like(support_reliability_sum, dtype=np.float32),
                where=support_face_pixels > 0,
            )

    return {
        "projected_faces": projected_faces,
        "visible_face_ids": visible_face_ids,
        "face_frontality": face_frontality.astype(np.float32),
        "visible_face_pixels": visible_face_pixels,
        "support_face_pixels": support_face_pixels,
        "support_face_reliability": support_face_reliability.astype(np.float32),
        "projected_face_area": projected_face_area.astype(np.float32),
        "depth_map": depth_map,
    }


def uv_to_canvas_coords(uv_coords: np.ndarray, texture_shape: Sequence[int]) -> np.ndarray:
    height, width = int(texture_shape[0]), int(texture_shape[1])
    coords = np.zeros_like(uv_coords, dtype=np.float32)
    coords[:, 0] = np.clip(uv_coords[:, 0], 0.0, 1.0) * float(width - 1)
    coords[:, 1] = (1.0 - np.clip(uv_coords[:, 1], 0.0, 1.0)) * float(height - 1)
    return coords


def project_proxy_vertices(camera: Any, proxy: FaceSurfaceProxy) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pixels, depths = project_world_points(camera, proxy.vertices_xyz)
    width = int(round(_scalar_from_attr(camera, "width")))
    height = int(round(_scalar_from_attr(camera, "height")))
    in_frame = (
        (depths > 0.0)
        & (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < height)
    )
    return pixels.astype(np.float32), depths.astype(np.float32), in_frame.astype(bool)


def map_view_points_to_uv(
    points_xy: np.ndarray,
    proxy: FaceSurfaceProxy,
    camera: Any,
    texture_shape: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    projected_vertices, _, _ = project_proxy_vertices(camera, proxy)
    face_pixels = projected_vertices[proxy.faces_vertex]
    face_uv_canvas = uv_to_canvas_coords(proxy.uv_coords, texture_shape)[proxy.faces_uv]

    mapped = np.zeros((points_xy.shape[0], 2), dtype=np.float32)
    valid = np.zeros((points_xy.shape[0],), dtype=bool)
    for point_index, point in enumerate(points_xy.astype(np.float32)):
        best_distance = float("inf")
        best_uv: Optional[np.ndarray] = None
        for tri_pixels, tri_uv in zip(face_pixels, face_uv_canvas):
            bary = _barycentric_coordinates(point, tri_pixels.astype(np.float32))
            if bary is not None:
                mapped[point_index] = bary @ tri_uv.astype(np.float32)
                valid[point_index] = True
                best_uv = mapped[point_index]
                break
            closest, bary_closest = _closest_point_barycentric(point.astype(np.float32), tri_pixels.astype(np.float32))
            dist = float(np.linalg.norm(point - closest))
            if dist < best_distance:
                best_distance = dist
                best_uv = bary_closest @ tri_uv.astype(np.float32)
        if not valid[point_index] and best_uv is not None and best_distance <= 24.0:
            mapped[point_index] = best_uv
            valid[point_index] = True
    return mapped, valid


def build_proxy_seam_mask(proxy: FaceSurfaceProxy, texture_shape: Sequence[int], radius: int = 3) -> np.ndarray:
    height, width = int(texture_shape[0]), int(texture_shape[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    uv_canvas = uv_to_canvas_coords(proxy.uv_coords, texture_shape)
    for seam_group in proxy.seam_groups:
        for uv_index in seam_group:
            x = int(round(float(uv_canvas[int(uv_index), 0])))
            y = int(round(float(uv_canvas[int(uv_index), 1])))
            cv2.circle(mask, (x, y), int(max(radius, 1)), 255, thickness=-1)
    return mask


def equalize_texture_across_seams(texture: np.ndarray, proxy: FaceSurfaceProxy, radius: int = 1) -> np.ndarray:
    if not proxy.seam_groups:
        return texture
    out = texture.copy()
    uv_canvas = uv_to_canvas_coords(proxy.uv_coords, texture.shape[:2])
    for seam_group in proxy.seam_groups:
        samples: List[np.ndarray] = []
        coords: List[Tuple[int, int]] = []
        for uv_index in seam_group:
            x = int(round(float(uv_canvas[int(uv_index), 0])))
            y = int(round(float(uv_canvas[int(uv_index), 1])))
            x = min(max(x, 0), texture.shape[1] - 1)
            y = min(max(y, 0), texture.shape[0] - 1)
            coords.append((x, y))
            samples.append(texture[y, x].astype(np.float32))
        if not samples:
            continue
        avg = np.mean(np.stack(samples, axis=0), axis=0)
        for x, y in coords:
            draw_radius = int(max(radius, 0))
            if out.ndim == 2:
                cv2.circle(out, (x, y), draw_radius, float(np.atleast_1d(avg)[0]), thickness=-1)
            else:
                cv2.circle(out, (x, y), draw_radius, tuple(float(v) for v in np.atleast_1d(avg)), thickness=-1)
    return out


def _warp_triangle_signal(
    source: np.ndarray,
    src_tri: np.ndarray,
    dst_tri: np.ndarray,
    dst_shape: Tuple[int, int],
    interp: int,
    support_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    dst_h, dst_w = dst_shape
    src_x0, src_y0, src_x1, src_y1 = _triangle_bbox(src_tri, source.shape[1], source.shape[0])
    dst_x0, dst_y0, dst_x1, dst_y1 = _triangle_bbox(dst_tri, dst_w, dst_h)
    if src_x1 <= src_x0 or src_y1 <= src_y0 or dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.float32)

    src_crop = source[src_y0:src_y1, src_x0:src_x1]
    src_local = src_tri - np.asarray([src_x0, src_y0], dtype=np.float32)
    dst_local = dst_tri - np.asarray([dst_x0, dst_y0], dtype=np.float32)
    matrix = cv2.getAffineTransform(src_local.astype(np.float32), dst_local.astype(np.float32))
    patch_w = dst_x1 - dst_x0
    patch_h = dst_y1 - dst_y0
    warped = cv2.warpAffine(
        src_crop,
        matrix,
        (patch_w, patch_h),
        flags=interp,
        borderMode=cv2.BORDER_REFLECT_101 if source.ndim == 3 else cv2.BORDER_CONSTANT,
    )
    tri_mask = _triangle_mask((patch_h, patch_w), dst_local.astype(np.float32))
    valid_mask = (tri_mask > 0).astype(np.float32)
    if support_mask is not None:
        src_mask_crop = support_mask[src_y0:src_y1, src_x0:src_x1]
        warped_mask = cv2.warpAffine(
            src_mask_crop.astype(np.uint8),
            matrix,
            (patch_w, patch_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        valid_mask *= (warped_mask > 0).astype(np.float32)
    return warped, valid_mask


def _warp_triangle_face_signal(
    source: np.ndarray,
    src_tri: np.ndarray,
    dst_tri: np.ndarray,
    dst_shape: Tuple[int, int],
    interp: int,
    visible_face_ids: np.ndarray,
    face_index: int,
) -> Tuple[np.ndarray, np.ndarray]:
    dst_h, dst_w = dst_shape
    src_x0, src_y0, src_x1, src_y1 = _triangle_bbox(src_tri, source.shape[1], source.shape[0])
    dst_x0, dst_y0, dst_x1, dst_y1 = _triangle_bbox(dst_tri, dst_w, dst_h)
    if src_x1 <= src_x0 or src_y1 <= src_y0 or dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.float32)

    src_crop = source[src_y0:src_y1, src_x0:src_x1]
    face_crop = visible_face_ids[src_y0:src_y1, src_x0:src_x1]
    src_local = src_tri - np.asarray([src_x0, src_y0], dtype=np.float32)
    dst_local = dst_tri - np.asarray([dst_x0, dst_y0], dtype=np.float32)
    matrix = cv2.getAffineTransform(src_local.astype(np.float32), dst_local.astype(np.float32))
    patch_w = dst_x1 - dst_x0
    patch_h = dst_y1 - dst_y0
    warped = cv2.warpAffine(
        src_crop,
        matrix,
        (patch_w, patch_h),
        flags=interp,
        borderMode=cv2.BORDER_REFLECT_101 if source.ndim == 3 else cv2.BORDER_CONSTANT,
    )
    tri_mask = _triangle_mask((patch_h, patch_w), dst_local.astype(np.float32))
    valid_mask = (tri_mask > 0).astype(np.float32)
    warped_face_ids = cv2.warpAffine(
        face_crop.astype(np.float32),
        matrix,
        (patch_w, patch_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=-1.0,
    )
    valid_mask *= (np.round(warped_face_ids).astype(np.int32) == int(face_index)).astype(np.float32)
    return warped, valid_mask


def _build_uv_view_sources(
    face_views: Sequence[Dict[str, Any]],
    matched_views: Sequence[Dict[str, Any]],
    anchor: CanonicalAnchor,
    proxy: FaceSurfaceProxy,
    texture_shape: Sequence[int],
    face_masks_by_view_key: Mapping[str, np.ndarray],
) -> Tuple[List[UVTextureViewSource], Optional[np.ndarray], Optional[np.ndarray]]:
    matched_by_key = {_view_key(view): view for view in matched_views}
    sources: List[UVTextureViewSource] = []
    anchor_landmarks_uv: Optional[np.ndarray] = None
    anchor_valid_landmarks: Optional[np.ndarray] = None

    for index, face_view in enumerate(face_views):
        view_key = _view_key(face_view)
        matched = matched_by_key.get(view_key)
        if matched is None:
            continue
        bgr = cv2.imread(str(face_view["raw_image_path"]))
        if bgr is None:
            continue
        image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if image_rgb is None:
            continue

        face_mask = face_masks_by_view_key.get(view_key)
        raster = _rasterize_visible_faces(
            proxy=proxy,
            camera=matched["camera"],
            image_shape=image_rgb.shape[:2],
            support_mask=face_mask,
        )
        if not np.any(raster["support_face_pixels"] > 0):
            continue

        sources.append(
            UVTextureViewSource(
                view_key=view_key,
                camera_id=face_view.get("camera_id"),
                image_idx=int(face_view["image_idx"]),
                image_rgb=image_rgb,
                projected_faces=raster["projected_faces"],
                visible_face_ids=raster["visible_face_ids"],
                face_frontality=raster["face_frontality"],
                visible_face_pixels=raster["visible_face_pixels"],
                support_face_pixels=raster["support_face_pixels"],
                support_face_reliability=raster["support_face_reliability"],
                projected_face_area=raster["projected_face_area"],
                base_weight=float(face_proxy_view_weight(face_views, index)),
                anchor_bonus=float(UV_FACE_ANCHOR_BONUS if view_key == anchor.view_key else 1.0),
            )
        )

        if view_key == anchor.view_key and face_view.get("landmarks"):
            landmarks = np.asarray(face_view["landmarks"], dtype=np.float32)
            anchor_landmarks_uv, anchor_valid_landmarks = map_view_points_to_uv(
                points_xy=landmarks,
                proxy=proxy,
                camera=matched["camera"],
                texture_shape=texture_shape,
            )

    return sources, anchor_landmarks_uv, anchor_valid_landmarks


def _collect_face_view_metrics(view_sources: Sequence[UVTextureViewSource]) -> Dict[str, np.ndarray]:
    if not view_sources:
        empty = np.zeros((0, 0), dtype=np.float32)
        return {
            "scores": empty,
            "support_counts": empty,
            "visible_counts": empty,
            "support_ratio": empty,
            "visible_norm": empty,
            "support_norm": empty,
            "frontality": empty,
            "support_reliability": empty,
            "projected_norm": empty,
        }

    support_counts = np.stack([source.support_face_pixels.astype(np.float32) for source in view_sources], axis=0)
    visible_counts = np.stack([source.visible_face_pixels.astype(np.float32) for source in view_sources], axis=0)
    frontality = np.stack([source.face_frontality.astype(np.float32) for source in view_sources], axis=0)
    projected_area = np.stack([source.projected_face_area.astype(np.float32) for source in view_sources], axis=0)
    support_reliability = np.stack(
        [source.support_face_reliability.astype(np.float32) for source in view_sources],
        axis=0,
    )
    support_ratio = np.divide(
        support_counts,
        np.maximum(visible_counts, 1.0),
        out=np.zeros_like(support_counts, dtype=np.float32),
        where=visible_counts > 0.0,
    )
    support_norm = support_counts / np.maximum(np.max(support_counts, axis=0, keepdims=True), 1.0)
    visible_norm = visible_counts / np.maximum(np.max(visible_counts, axis=0, keepdims=True), 1.0)
    projected_norm = projected_area / np.maximum(np.max(projected_area, axis=0, keepdims=True), 1.0)
    view_prior = np.asarray(
        [
            0.80 + 0.15 * float(source.base_weight) + 0.05 * max(float(source.anchor_bonus) - 1.0, 0.0)
            for source in view_sources
        ],
        dtype=np.float32,
    )[:, None]

    scores = (
        0.20 * support_ratio
        + 0.15 * support_norm
        + 0.20 * visible_norm
        + 0.20 * projected_norm
        + 0.15 * np.clip(frontality, 0.0, 1.0)
        + 0.10 * np.clip(support_reliability, 0.0, 1.0)
    ) * view_prior
    scores[support_counts < float(UV_FACE_MIN_SUPPORT_PIXELS)] = 0.0
    scores[support_ratio < 0.10] = 0.0
    scores[frontality <= 1e-4] = 0.0
    scores[projected_area <= 1.0] = 0.0
    return {
        "scores": scores.astype(np.float32),
        "support_counts": support_counts.astype(np.float32),
        "visible_counts": visible_counts.astype(np.float32),
        "support_ratio": support_ratio.astype(np.float32),
        "visible_norm": visible_norm.astype(np.float32),
        "support_norm": support_norm.astype(np.float32),
        "frontality": np.clip(frontality, 0.0, 1.0).astype(np.float32),
        "support_reliability": np.clip(support_reliability, 0.0, 1.0).astype(np.float32),
        "projected_norm": projected_norm.astype(np.float32),
    }


def _rank_face_candidates(face_scores: np.ndarray) -> np.ndarray:
    positive = np.flatnonzero(face_scores > float(UV_FACE_SCORE_FLOOR))
    if positive.size == 0:
        return positive.astype(np.int32)
    ordered = positive[np.argsort(face_scores[positive])[::-1]]
    return ordered.astype(np.int32)


def _face_margin(face_scores: np.ndarray, ordered_candidates: np.ndarray) -> float:
    if ordered_candidates.size == 0:
        return 0.0
    best = float(face_scores[int(ordered_candidates[0])])
    if best <= 1e-8:
        return 0.0
    second = float(face_scores[int(ordered_candidates[1])]) if ordered_candidates.size > 1 else 0.0
    return float(max(best - second, 0.0) / best)


def _face_is_reliable(
    metrics: Dict[str, np.ndarray],
    face_index: int,
    best_view_index: int,
    score_margin: float,
) -> bool:
    return bool(
        metrics["support_ratio"][best_view_index, face_index] >= float(UV_RELIABLE_SUPPORT_RATIO)
        and metrics["frontality"][best_view_index, face_index] >= float(UV_RELIABLE_FRONTALITY)
        and score_margin >= float(UV_RELIABLE_MARGIN_FLOOR)
    )


def _smooth_face_scores(
    face_scores: np.ndarray,
    face_neighbors: Sequence[Sequence[int]],
) -> np.ndarray:
    if face_scores.size == 0 or not face_neighbors:
        return face_scores.astype(np.float32, copy=True)

    raw_scores = face_scores.astype(np.float32, copy=True)
    smoothed = raw_scores.copy()
    num_faces = raw_scores.shape[1]
    num_iters = max(int(UV_FACE_SMOOTHING_ITERS), 0)
    if num_iters == 0:
        return smoothed

    for _ in range(num_iters):
        updated = smoothed.copy()
        for face_index in range(num_faces):
            neighbors = face_neighbors[face_index]
            if not neighbors:
                continue
            ordered = _rank_face_candidates(raw_scores[:, face_index])
            if ordered.size == 0:
                continue
            score_margin = _face_margin(raw_scores[:, face_index], ordered)
            alpha = float(UV_FACE_SMOOTHING_STRENGTH) * max(0.0, 1.0 - score_margin)
            if alpha <= 1e-6:
                continue
            neighbor_scores = np.mean(smoothed[:, list(neighbors)], axis=1)
            updated[:, face_index] = (1.0 - alpha) * raw_scores[:, face_index] + alpha * neighbor_scores
        updated[raw_scores <= 0.0] = 0.0
        smoothed = updated
    return smoothed.astype(np.float32)


def _optimize_face_labels(
    raw_face_scores: np.ndarray,
    init_face_scores: np.ndarray,
    face_neighbors: Sequence[Sequence[int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if raw_face_scores.size == 0:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    num_views, num_faces = raw_face_scores.shape
    labels = np.full((num_faces,), -1, dtype=np.int32)
    candidate_counts = np.count_nonzero(raw_face_scores > float(UV_FACE_SCORE_FLOOR), axis=0).astype(np.int32)
    init_best = np.argmax(init_face_scores, axis=0).astype(np.int32)
    init_best_score = np.max(init_face_scores, axis=0)
    labels[init_best_score > float(UV_FACE_SCORE_FLOOR)] = init_best[init_best_score > float(UV_FACE_SCORE_FLOOR)]
    face_order = np.argsort(init_best_score)[::-1]

    for _ in range(max(int(UV_LABEL_OPTIMIZATION_ITERS), 0)):
        changed = False
        for face_index in face_order.tolist():
            candidate_order = _rank_face_candidates(raw_face_scores[:, face_index])
            if candidate_order.size == 0:
                labels[face_index] = -1
                continue
            candidate_labels: set[int] = set(candidate_order[: int(UV_LABEL_MAX_CANDIDATES)].tolist())
            current_label = int(labels[face_index])
            if current_label >= 0:
                candidate_labels.add(current_label)
            for neighbor_index in face_neighbors[face_index]:
                neighbor_label = int(labels[int(neighbor_index)])
                if neighbor_label >= 0 and raw_face_scores[neighbor_label, face_index] > float(UV_FACE_SCORE_FLOOR):
                    candidate_labels.add(neighbor_label)

            best_label = current_label
            best_energy = -np.inf
            second_best = -np.inf
            for candidate_label in sorted(candidate_labels):
                unary = float(raw_face_scores[candidate_label, face_index])
                if unary <= float(UV_FACE_SCORE_FLOOR):
                    continue
                neighbor_labels = [int(labels[int(n)]) for n in face_neighbors[face_index] if int(labels[int(n)]) >= 0]
                if neighbor_labels:
                    same_ratio = float(np.mean([1.0 if label == candidate_label else 0.0 for label in neighbor_labels]))
                else:
                    same_ratio = 0.0
                stickiness = 1.0 if candidate_label == current_label and current_label >= 0 else 0.0
                energy = (
                    unary
                    + float(UV_LABEL_SMOOTHNESS_WEIGHT) * same_ratio
                    + float(UV_LABEL_STICKINESS_WEIGHT) * stickiness
                )
                if energy > best_energy:
                    second_best = best_energy
                    best_energy = energy
                    best_label = candidate_label
                elif energy > second_best:
                    second_best = energy

            if best_label != current_label:
                labels[face_index] = int(best_label)
                changed = True
        if not changed:
            break

    owner_energy = np.zeros((num_faces,), dtype=np.float32)
    owner_margin = np.zeros((num_faces,), dtype=np.float32)
    for face_index in range(num_faces):
        label = int(labels[face_index])
        if label < 0:
            continue
        candidate_order = _rank_face_candidates(raw_face_scores[:, face_index])
        candidate_labels: set[int] = set(candidate_order[: int(UV_LABEL_MAX_CANDIDATES)].tolist())
        candidate_labels.add(label)
        for neighbor_index in face_neighbors[face_index]:
            neighbor_label = int(labels[int(neighbor_index)])
            if neighbor_label >= 0 and raw_face_scores[neighbor_label, face_index] > float(UV_FACE_SCORE_FLOOR):
                candidate_labels.add(neighbor_label)

        neighbor_labels = [int(labels[int(n)]) for n in face_neighbors[face_index] if int(labels[int(n)]) >= 0]
        energies: List[Tuple[int, float]] = []
        for candidate_label in sorted(candidate_labels):
            unary = float(raw_face_scores[candidate_label, face_index])
            if unary <= float(UV_FACE_SCORE_FLOOR):
                continue
            if neighbor_labels:
                same_ratio = float(np.mean([1.0 if other == candidate_label else 0.0 for other in neighbor_labels]))
            else:
                same_ratio = 0.0
            stickiness = 1.0 if candidate_label == label else 0.0
            energy = (
                unary
                + float(UV_LABEL_SMOOTHNESS_WEIGHT) * same_ratio
                + float(UV_LABEL_STICKINESS_WEIGHT) * stickiness
            )
            energies.append((candidate_label, energy))
        if not energies:
            labels[face_index] = -1
            continue
        energies.sort(key=lambda item: item[1], reverse=True)
        owner_energy[face_index] = float(energies[0][1])
        second = float(energies[1][1]) if len(energies) > 1 else 0.0
        denom = max(float(energies[0][1]), 1e-6)
        owner_margin[face_index] = float(max(energies[0][1] - second, 0.0) / denom)

    return labels.astype(np.int32), owner_energy.astype(np.float32), owner_margin.astype(np.float32), candidate_counts


def _shared_face_edge_uv(
    proxy: FaceSurfaceProxy,
    face_index: int,
    neighbor_index: int,
    uv_canvas: np.ndarray,
) -> Optional[np.ndarray]:
    tri_vertices = proxy.faces_vertex[int(face_index)]
    neighbor_vertices = set(int(v) for v in proxy.faces_vertex[int(neighbor_index)])
    shared_local_indices = [local_idx for local_idx, vid in enumerate(tri_vertices.tolist()) if int(vid) in neighbor_vertices]
    if len(shared_local_indices) < 2:
        return None
    uv_indices = proxy.faces_uv[int(face_index)][shared_local_indices[:2]]
    return uv_canvas[uv_indices].astype(np.float32)


def _edge_feather_weights(
    edge_uv: np.ndarray,
    dst_tri: np.ndarray,
    patch_shape: Tuple[int, int],
    patch_origin_xy: Tuple[int, int],
    feather_px: float,
) -> np.ndarray:
    patch_h, patch_w = int(patch_shape[0]), int(patch_shape[1])
    if patch_h <= 0 or patch_w <= 0:
        return np.zeros((0, 0), dtype=np.float32)

    edge_local = edge_uv.astype(np.float32) - np.asarray([float(patch_origin_xy[0]), float(patch_origin_xy[1])], dtype=np.float32)
    tri_local = dst_tri.astype(np.float32) - np.asarray([float(patch_origin_xy[0]), float(patch_origin_xy[1])], dtype=np.float32)
    tri_mask = (_triangle_mask((patch_h, patch_w), tri_local) > 0).astype(np.uint8)
    if not np.any(tri_mask > 0):
        return np.zeros((patch_h, patch_w), dtype=np.float32)

    line_core = np.zeros((patch_h, patch_w), dtype=np.uint8)
    p0 = tuple(int(round(v)) for v in edge_local[0])
    p1 = tuple(int(round(v)) for v in edge_local[1])
    cv2.line(line_core, p0, p1, 255, thickness=1)
    inverse_line = np.where(line_core > 0, 0, 255).astype(np.uint8)
    dist = cv2.distanceTransform(inverse_line, cv2.DIST_L2, 3)
    weights = np.clip(1.0 - dist / max(float(feather_px), 1.0), 0.0, 1.0).astype(np.float32)
    weights *= tri_mask.astype(np.float32)
    return weights


def project_texture_to_view(
    texture: np.ndarray,
    proxy: FaceSurfaceProxy,
    camera: Any,
    image_shape: Sequence[int],
    valid_mask: Optional[np.ndarray] = None,
    fill_small_holes: bool = False,
    small_hole_radius_px: int = 3,
    trusted_erode_px: int = 1,
    return_trusted_mask: bool = False,
) -> Tuple[np.ndarray, ...]:
    """Project a UV texture into view-space via per-triangle affine warps.

    Args:
        fill_small_holes: If True, fill pixel-scale salt-and-pepper holes that
            sit inside a larger coverage region using ``cv2.inpaint``. This
            does not touch the outer boundary of the coverage map, so large
            unsupported areas stay zero.
        small_hole_radius_px: Hole radius (in pixels) treated as "small" for
            the inpaint pass. 3 px is enough to close the 1-2 px gaps that
            appear between adjacent triangles after rounding.
        trusted_erode_px: Pixels to erode the original coverage mask by when
            building the trusted-supervision mask. This excludes the stretched
            per-triangle boundary where grazing triangles produce unreliable
            color.
        return_trusted_mask: If True, return a third array that marks only
            pixels with *original* (non-inpainted) triangle support, minus the
            boundary band. This is the signal refinement should actually
            supervise against.
    """
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    if texture.ndim == 2:
        accum = np.zeros((image_h, image_w), dtype=np.float32)
    else:
        accum = np.zeros((image_h, image_w, texture.shape[2]), dtype=np.float32)
    weight_sum = np.zeros((image_h, image_w), dtype=np.float32)

    projected_vertices, _, _ = project_proxy_vertices(camera, proxy)
    uv_canvas = uv_to_canvas_coords(proxy.uv_coords, texture.shape[:2])
    src_faces = uv_canvas[proxy.faces_uv]
    dst_faces = projected_vertices[proxy.faces_vertex]

    for src_tri, dst_tri in zip(src_faces, dst_faces):
        warped, valid = _warp_triangle_signal(
            source=texture,
            src_tri=src_tri.astype(np.float32),
            dst_tri=dst_tri.astype(np.float32),
            dst_shape=(image_h, image_w),
            interp=cv2.INTER_NEAREST if texture.ndim == 2 else cv2.INTER_LINEAR,
            support_mask=valid_mask,
        )
        if warped.size == 0 or not np.any(valid > 0.0):
            continue
        dst_x0, dst_y0, dst_x1, dst_y1 = _triangle_bbox(dst_tri, image_w, image_h)
        if texture.ndim == 2:
            accum[dst_y0:dst_y1, dst_x0:dst_x1] += warped.astype(np.float32) * valid
        else:
            accum[dst_y0:dst_y1, dst_x0:dst_x1] += warped.astype(np.float32) * valid[..., None]
        weight_sum[dst_y0:dst_y1, dst_x0:dst_x1] += valid

    original_coverage_bool = weight_sum > 0.0
    coverage = original_coverage_bool.astype(np.uint8) * 255
    if texture.ndim == 2:
        rendered = np.zeros((image_h, image_w), dtype=np.uint8)
        if np.any(original_coverage_bool):
            normalized = np.zeros((image_h, image_w), dtype=np.float32)
            normalized[original_coverage_bool] = accum[original_coverage_bool] / weight_sum[original_coverage_bool]
            rendered = np.clip(np.round(normalized), 0, 255).astype(np.uint8)
    else:
        rendered = np.zeros_like(accum, dtype=np.uint8)
        if np.any(original_coverage_bool):
            normalized = np.zeros_like(accum, dtype=np.float32)
            normalized[original_coverage_bool] = (
                accum[original_coverage_bool] / weight_sum[original_coverage_bool, None]
            )
            rendered = np.clip(np.round(normalized), 0, 255).astype(np.uint8)

    small_hole_mask: Optional[np.ndarray] = None
    if bool(fill_small_holes) and int(small_hole_radius_px) > 0 and np.any(original_coverage_bool):
        radius = int(max(1, small_hole_radius_px))
        closed = cv2.morphologyEx(
            coverage,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)),
        )
        small_hole_mask = np.logical_and(closed > 0, ~original_coverage_bool).astype(np.uint8) * 255
        if np.any(small_hole_mask > 0):
            rendered = cv2.inpaint(rendered, small_hole_mask, radius + 1, cv2.INPAINT_TELEA)
            coverage = np.logical_or(original_coverage_bool, small_hole_mask > 0).astype(np.uint8) * 255

    if return_trusted_mask:
        trusted_bool = original_coverage_bool.copy()
        if int(trusted_erode_px) > 0 and np.any(trusted_bool):
            erode_r = int(trusted_erode_px)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r * 2 + 1, erode_r * 2 + 1))
            trusted_bool = cv2.erode(trusted_bool.astype(np.uint8), kernel) > 0
        trusted_mask = trusted_bool.astype(np.uint8) * 255
        return rendered, coverage, trusted_mask
    return rendered, coverage


def _semantic_face_weight(
    raster: Mapping[str, np.ndarray],
    face_index: int,
) -> float:
    visible = float(raster["visible_face_pixels"][face_index])
    if visible <= 0.0:
        return 0.0
    support = float(raster["support_face_pixels"][face_index])
    support_ratio = support / max(visible, 1.0)
    frontality = float(np.clip(raster["face_frontality"][face_index], 0.0, 1.0))
    projected_area = float(raster["projected_face_area"][face_index])
    max_area = float(np.max(raster["projected_face_area"])) if raster["projected_face_area"].size else 1.0
    projected_norm = projected_area / max(max_area, 1.0)
    reliability = float(np.clip(raster["support_face_reliability"][face_index], 0.0, 1.0))
    return float(
        0.35 * frontality
        + 0.25 * np.clip(support_ratio, 0.0, 1.0)
        + 0.20 * np.clip(projected_norm, 0.0, 1.0)
        + 0.20 * reliability
    )


def project_view_signal_to_uv(
    signal: np.ndarray,
    proxy: FaceSurfaceProxy,
    camera: Any,
    texture_shape: Sequence[int],
    face_mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    texture_h, texture_w = int(texture_shape[0]), int(texture_shape[1])
    raster = _rasterize_visible_faces(
        proxy=proxy,
        camera=camera,
        image_shape=signal.shape[:2],
        support_mask=face_mask,
    )

    signal_float = signal.astype(np.float32)
    if signal_float.ndim == 2:
        accum = np.zeros((texture_h, texture_w), dtype=np.float32)
    else:
        accum = np.zeros((texture_h, texture_w, signal_float.shape[2]), dtype=np.float32)
    weight_sum = np.zeros((texture_h, texture_w), dtype=np.float32)
    support_count = np.zeros((texture_h, texture_w), dtype=np.uint16)

    uv_canvas = uv_to_canvas_coords(proxy.uv_coords, (texture_h, texture_w))
    dst_faces = uv_canvas[proxy.faces_uv].astype(np.float32)
    src_faces = raster["projected_faces"].astype(np.float32)
    interp = cv2.INTER_NEAREST if signal_float.ndim == 2 else cv2.INTER_LINEAR

    for face_index, (src_tri, dst_tri) in enumerate(zip(src_faces, dst_faces)):
        face_weight = _semantic_face_weight(raster, face_index)
        if face_weight <= 1e-6:
            continue
        warped, valid = _warp_triangle_face_signal(
            source=signal_float,
            src_tri=src_tri,
            dst_tri=dst_tri,
            dst_shape=(texture_h, texture_w),
            interp=interp,
            visible_face_ids=raster["visible_face_ids"],
            face_index=int(face_index),
        )
        if warped.size == 0 or not np.any(valid > 0.0):
            continue
        dst_x0, dst_y0, dst_x1, dst_y1 = _triangle_bbox(dst_tri, texture_w, texture_h)
        patch_weight = valid.astype(np.float32) * float(face_weight)
        if signal_float.ndim == 2:
            accum[dst_y0:dst_y1, dst_x0:dst_x1] += warped.astype(np.float32) * patch_weight
        else:
            accum[dst_y0:dst_y1, dst_x0:dst_x1] += warped.astype(np.float32) * patch_weight[..., None]
        weight_sum[dst_y0:dst_y1, dst_x0:dst_x1] += patch_weight
        support_count[dst_y0:dst_y1, dst_x0:dst_x1] += (valid > 0.0).astype(np.uint16)

    projected = np.zeros_like(accum, dtype=np.float32)
    nonzero = weight_sum > 0.0
    if signal_float.ndim == 2:
        projected[nonzero] = accum[nonzero] / weight_sum[nonzero]
    else:
        projected[nonzero] = accum[nonzero] / weight_sum[nonzero, None]
    return {
        "signal": projected.astype(np.float32),
        "weight_sum": weight_sum.astype(np.float32),
        "support_count": support_count.astype(np.uint16),
    }


def accumulate_view_semantics_to_uv(
    parsed_views: Mapping[str, Any],
    matched_views: Sequence[Dict[str, Any]],
    proxy: FaceSurfaceProxy,
    texture_shape: Sequence[int],
    face_masks_by_view_key: Mapping[str, np.ndarray],
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """Project per-view parser class probabilities into UV and summarize them.

    Returns a dict with:
      - probability_maps: {class_name -> [H, W] float32 in [0, 1]}
      - support_map: [H, W] float32, sum of per-view projection weights
      - entropy_map: [H, W] float32, Shannon entropy of the UV probability
        mixture (0 where no support).
    """
    matched_by_key = {_view_key(view): view for view in matched_views}
    texture_h, texture_w = int(texture_shape[0]), int(texture_shape[1])

    class_prob_accum: Dict[str, np.ndarray] = {
        name: np.zeros((texture_h, texture_w), dtype=np.float32) for name in class_names
    }
    support_map = np.zeros((texture_h, texture_w), dtype=np.float32)

    for view_key, parsed in parsed_views.items():
        matched = matched_by_key.get(str(view_key))
        if matched is None:
            continue
        face_mask = face_masks_by_view_key.get(str(view_key))
        view_weight_sum: Optional[np.ndarray] = None
        for class_name in class_names:
            if class_name not in parsed.confidence_maps:
                continue
            projected = project_view_signal_to_uv(
                signal=parsed.confidence_maps[class_name],
                proxy=proxy,
                camera=matched["camera"],
                texture_shape=texture_shape,
                face_mask=face_mask,
            )
            prob = projected["signal"]
            w = projected["weight_sum"]
            class_prob_accum[class_name] += prob * w
            if view_weight_sum is None:
                view_weight_sum = w.astype(np.float32, copy=True)
        if view_weight_sum is not None:
            support_map += view_weight_sum

    probability_maps: Dict[str, np.ndarray] = {}
    safe = support_map > 0.0
    for class_name in class_names:
        prob = np.zeros((texture_h, texture_w), dtype=np.float32)
        prob[safe] = class_prob_accum[class_name][safe] / support_map[safe]
        probability_maps[class_name] = np.clip(prob, 0.0, 1.0).astype(np.float32)

    entropy_map = np.zeros((texture_h, texture_w), dtype=np.float32)
    if probability_maps:
        stacked = np.stack([probability_maps[name] for name in class_names], axis=0)
        total = stacked.sum(axis=0)
        total_safe = total > 1e-6
        norm = np.where(total_safe, total, 1.0)
        normed = stacked / norm[None, ...]
        log_terms = np.where(normed > 0.0, normed * np.log(np.clip(normed, 1e-6, 1.0)), 0.0)
        entropy_map = (-log_terms.sum(axis=0)).astype(np.float32)
        entropy_map[~total_safe] = 0.0

    return {
        "probability_maps": probability_maps,
        "support_map": support_map.astype(np.float32),
        "entropy_map": entropy_map.astype(np.float32),
    }


def build_uv_texture(
    face_views: Sequence[Dict[str, Any]],
    matched_views: Sequence[Dict[str, Any]],
    anchor: CanonicalAnchor,
    proxy: FaceSurfaceProxy,
    texture_size: int,
    face_masks_by_view_key: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    texture_h = texture_w = int(texture_size)
    view_sources, anchor_landmarks_uv, anchor_valid_landmarks = _build_uv_view_sources(
        face_views=face_views,
        matched_views=matched_views,
        anchor=anchor,
        proxy=proxy,
        texture_shape=(texture_h, texture_w),
        face_masks_by_view_key=face_masks_by_view_key,
    )
    if not view_sources:
        raise ValueError("Failed to build a UV texture from the provided views.")
    if anchor_landmarks_uv is None or anchor_valid_landmarks is None:
        raise ValueError("Anchor view landmarks could not be mapped into UV space.")

    raw_metrics = _collect_face_view_metrics(view_sources)
    raw_face_scores = raw_metrics["scores"]
    init_face_scores = _smooth_face_scores(raw_face_scores, proxy.face_neighbors)
    face_labels, label_owner_scores, label_margin_scores, candidate_counts = _optimize_face_labels(
        raw_face_scores=raw_face_scores,
        init_face_scores=init_face_scores,
        face_neighbors=proxy.face_neighbors,
    )
    face_order = np.argsort(label_owner_scores)[::-1]

    texture_float = np.zeros((texture_h, texture_w, 3), dtype=np.float32)
    valid_mask_bool = np.zeros((texture_h, texture_w), dtype=bool)
    reliable_mask_bool = np.zeros((texture_h, texture_w), dtype=bool)
    owner_view_map = np.full((texture_h, texture_w), -1, dtype=np.int16)
    owner_score_map = np.zeros((texture_h, texture_w), dtype=np.float32)
    score_margin_map = np.zeros((texture_h, texture_w), dtype=np.float32)
    candidate_count_map = np.zeros((texture_h, texture_w), dtype=np.float32)
    raw_owner_score_map = np.zeros((texture_h, texture_w), dtype=np.float32)

    uv_canvas = uv_to_canvas_coords(proxy.uv_coords, (texture_h, texture_w))
    dst_faces = uv_canvas[proxy.faces_uv].astype(np.float32)

    per_view_meta: List[Dict[str, Any]] = []
    owned_faces = np.zeros((len(view_sources),), dtype=np.int32)
    fallback_faces = np.zeros((len(view_sources),), dtype=np.int32)
    filled_texels = np.zeros((len(view_sources),), dtype=np.int32)
    fallback_texels = np.zeros((len(view_sources),), dtype=np.int32)

    for face_index in face_order.tolist():
        owner_label = int(face_labels[int(face_index)])
        if owner_label < 0:
            continue
        dst_tri = dst_faces[int(face_index)].astype(np.float32)
        ordered_candidates = _rank_face_candidates(raw_face_scores[:, face_index])
        if ordered_candidates.size == 0:
            continue
        ordered = np.concatenate(
            [
                np.asarray([owner_label], dtype=np.int32),
                ordered_candidates[ordered_candidates != owner_label],
            ],
            axis=0,
        )
        ordered = ordered[: max(int(UV_FACE_FALLBACK_VIEWS), 1)]
        score_margin = float(label_margin_scores[int(face_index)])
        candidate_count = int(candidate_counts[int(face_index)])
        reliable_face = _face_is_reliable(raw_metrics, int(face_index), owner_label, score_margin)
        primary_filled = False

        for rank, view_index in enumerate(ordered.tolist()):
            source = view_sources[int(view_index)]
            warped, valid = _warp_triangle_face_signal(
                source=source.image_rgb,
                src_tri=source.projected_faces[int(face_index)].astype(np.float32),
                dst_tri=dst_tri,
                dst_shape=(texture_h, texture_w),
                interp=cv2.INTER_LINEAR,
                visible_face_ids=source.visible_face_ids,
                face_index=int(face_index),
            )
            if warped.size == 0 or not np.any(valid > 0.0):
                continue

            dst_x0, dst_y0, dst_x1, dst_y1 = _triangle_bbox(dst_tri, texture_w, texture_h)
            if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
                continue

            valid_patch = valid > 0.0
            patch_filled = valid_mask_bool[dst_y0:dst_y1, dst_x0:dst_x1]
            write_mask = np.logical_and(valid_patch, np.logical_not(patch_filled))
            if not np.any(write_mask):
                continue

            patch_rgb = texture_float[dst_y0:dst_y1, dst_x0:dst_x1]
            patch_rgb[write_mask] = warped.astype(np.float32)[write_mask]
            patch_filled[write_mask] = True

            owner_patch = owner_view_map[dst_y0:dst_y1, dst_x0:dst_x1]
            owner_patch[write_mask] = int(view_index)
            owner_score_patch = owner_score_map[dst_y0:dst_y1, dst_x0:dst_x1]
            owner_score_patch[write_mask] = float(label_owner_scores[int(face_index)])
            raw_owner_patch = raw_owner_score_map[dst_y0:dst_y1, dst_x0:dst_x1]
            raw_owner_patch[write_mask] = float(raw_face_scores[int(view_index), int(face_index)])
            margin_patch = score_margin_map[dst_y0:dst_y1, dst_x0:dst_x1]
            margin_patch[write_mask] = float(score_margin if rank == 0 else 0.0)
            candidate_patch = candidate_count_map[dst_y0:dst_y1, dst_x0:dst_x1]
            candidate_patch[write_mask] = float(candidate_count)
            reliable_patch = reliable_mask_bool[dst_y0:dst_y1, dst_x0:dst_x1]
            reliable_patch[write_mask] = bool(rank == 0 and reliable_face)

            written = int(np.count_nonzero(write_mask))
            filled_texels[int(view_index)] += written
            if rank == 0:
                primary_filled = True
            else:
                fallback_texels[int(view_index)] += written
                fallback_faces[int(view_index)] += 1

        if primary_filled:
            owned_faces[owner_label] += 1

    if not np.any(valid_mask_bool):
        raise ValueError("Failed to build a UV texture from the provided views.")

    for face_index in face_order.tolist():
        owner_label = int(face_labels[int(face_index)])
        if owner_label < 0:
            continue
        owner_source = view_sources[owner_label]
        dst_tri = dst_faces[int(face_index)].astype(np.float32)
        dst_x0, dst_y0, dst_x1, dst_y1 = _triangle_bbox(dst_tri, texture_w, texture_h)
        if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
            continue

        patch_h = dst_y1 - dst_y0
        patch_w = dst_x1 - dst_x0
        boundary_weights_by_label: Dict[int, np.ndarray] = {}
        for neighbor_index in proxy.face_neighbors[int(face_index)]:
            alt_label = int(face_labels[int(neighbor_index)])
            if alt_label < 0 or alt_label == owner_label:
                continue
            alt_ratio = float(raw_face_scores[alt_label, int(face_index)] / max(raw_face_scores[owner_label, int(face_index)], 1e-6))
            if alt_ratio < float(UV_BOUNDARY_MIN_ALT_RATIO):
                continue
            edge_uv = _shared_face_edge_uv(proxy, int(face_index), int(neighbor_index), uv_canvas)
            if edge_uv is None:
                continue
            edge_weights = _edge_feather_weights(
                edge_uv=edge_uv,
                dst_tri=dst_tri,
                patch_shape=(patch_h, patch_w),
                patch_origin_xy=(dst_x0, dst_y0),
                feather_px=float(UV_BOUNDARY_FEATHER_PX),
            )
            if not np.any(edge_weights > 0.0):
                continue
            existing = boundary_weights_by_label.get(alt_label)
            if existing is None:
                boundary_weights_by_label[alt_label] = edge_weights
            else:
                boundary_weights_by_label[alt_label] = np.maximum(existing, edge_weights)

        if not boundary_weights_by_label:
            continue

        patch_rgb = texture_float[dst_y0:dst_y1, dst_x0:dst_x1]
        for alt_label, edge_weights in boundary_weights_by_label.items():
            alt_source = view_sources[int(alt_label)]
            alt_warped, alt_valid = _warp_triangle_face_signal(
                source=alt_source.image_rgb,
                src_tri=alt_source.projected_faces[int(face_index)].astype(np.float32),
                dst_tri=dst_tri,
                dst_shape=(texture_h, texture_w),
                interp=cv2.INTER_LINEAR,
                visible_face_ids=alt_source.visible_face_ids,
                face_index=int(face_index),
            )
            if alt_warped.size == 0 or not np.any(alt_valid > 0.0):
                continue
            alt_ratio = float(raw_face_scores[alt_label, int(face_index)] / max(raw_face_scores[owner_label, int(face_index)], 1e-6))
            alpha = (
                edge_weights
                * (alt_valid > 0.0).astype(np.float32)
                * float(UV_BOUNDARY_BLEND_STRENGTH)
                * float(np.clip(alt_ratio, 0.0, 1.0))
            )
            if not np.any(alpha > 0.0):
                continue
            patch_rgb[:] = patch_rgb * (1.0 - alpha[..., None]) + alt_warped.astype(np.float32) * alpha[..., None]

    texture_rgb = np.clip(np.round(texture_float), 0.0, 255.0).astype(np.uint8)
    texture_rgb = equalize_texture_across_seams(texture_rgb, proxy, radius=0)
    valid_mask = valid_mask_bool.astype(np.uint8) * 255
    reliable_valid_mask = reliable_mask_bool.astype(np.uint8) * 255
    support_count = candidate_count_map.astype(np.float32)

    confidence = np.zeros((texture_h, texture_w), dtype=np.uint8)
    if np.any(owner_score_map > 0.0):
        conf = owner_score_map / max(float(np.max(owner_score_map)), 1.0)
        conf *= 0.5 + 0.5 * np.clip(score_margin_map, 0.0, 1.0)
        conf[~valid_mask_bool] = 0.0
        confidence = np.clip(np.round(conf * 255.0), 0, 255).astype(np.uint8)

    for view_index, source in enumerate(view_sources):
        candidate_faces = raw_face_scores[view_index] > float(UV_FACE_SCORE_FLOOR)
        per_view_meta.append(
            {
                "view_index": int(view_index),
                "view_key": source.view_key,
                "weight": float(source.base_weight),
                "anchor_bonus": float(source.anchor_bonus),
                "camera_id": source.camera_id,
                "image_idx": int(source.image_idx),
                "candidate_faces": int(np.count_nonzero(candidate_faces)),
                "owned_faces": int(owned_faces[view_index]),
                "fallback_faces": int(fallback_faces[view_index]),
                "selected_texels": int(filled_texels[view_index]),
                "fallback_texels": int(fallback_texels[view_index]),
                "mean_candidate_score": float(np.mean(init_face_scores[view_index][candidate_faces])) if np.any(candidate_faces) else 0.0,
                "mean_raw_candidate_score": float(np.mean(raw_face_scores[view_index][candidate_faces])) if np.any(candidate_faces) else 0.0,
                "mean_support_ratio": float(np.mean(raw_metrics["support_ratio"][view_index][candidate_faces])) if np.any(candidate_faces) else 0.0,
                "mean_projected_norm": float(np.mean(raw_metrics["projected_norm"][view_index][candidate_faces])) if np.any(candidate_faces) else 0.0,
            }
        )

    return {
        "texture_rgb": texture_rgb,
        "alpha": valid_mask,
        "valid_mask": valid_mask,
        "reliable_valid_mask": reliable_valid_mask,
        "confidence": confidence,
        "support_count": support_count.astype(np.float32),
        "anchor_landmarks_uv": anchor_landmarks_uv,
        "anchor_landmarks_valid": anchor_valid_landmarks.astype(bool),
        "per_view_meta": per_view_meta,
        "owner_view_map": owner_view_map.astype(np.int16),
        "owner_score_map": owner_score_map.astype(np.float32),
        "raw_owner_score_map": raw_owner_score_map.astype(np.float32),
        "score_margin_map": score_margin_map.astype(np.float32),
        "candidate_count_map": candidate_count_map.astype(np.float32),
        "uv_texture_strategy": {
            "selection": "face_label_optimization",
            "score_floor": float(UV_FACE_SCORE_FLOOR),
            "min_support_pixels": int(UV_FACE_MIN_SUPPORT_PIXELS),
            "fallback_views": int(UV_FACE_FALLBACK_VIEWS),
            "anchor_bonus": float(UV_FACE_ANCHOR_BONUS),
            "support_fade_px": float(UV_SUPPORT_FADE_PX),
            "face_smoothing_strength": float(UV_FACE_SMOOTHING_STRENGTH),
            "face_smoothing_iters": int(UV_FACE_SMOOTHING_ITERS),
            "label_optimization_iters": int(UV_LABEL_OPTIMIZATION_ITERS),
            "label_smoothness_weight": float(UV_LABEL_SMOOTHNESS_WEIGHT),
            "label_stickiness_weight": float(UV_LABEL_STICKINESS_WEIGHT),
            "label_max_candidates": int(UV_LABEL_MAX_CANDIDATES),
            "boundary_feather_px": float(UV_BOUNDARY_FEATHER_PX),
            "boundary_blend_strength": float(UV_BOUNDARY_BLEND_STRENGTH),
            "boundary_min_alt_ratio": float(UV_BOUNDARY_MIN_ALT_RATIO),
            "reliable_margin_floor": float(UV_RELIABLE_MARGIN_FLOOR),
            "reliable_support_ratio": float(UV_RELIABLE_SUPPORT_RATIO),
            "reliable_frontality": float(UV_RELIABLE_FRONTALITY),
            "face_score": "support_ratio_support_area_visible_area_projected_area_frontality_boundary_reliability",
        },
    }


def assign_uv_coordinates(
    selected_gaussian_ids: Sequence[int],
    gaussian_centers: np.ndarray,
    matched_views: Sequence[Dict[str, Any]],
    face_masks_by_view_key: Mapping[str, np.ndarray],
    proxy: FaceSurfaceProxy,
    texture_shape: Sequence[int],
) -> List[CanonicalGaussianRecord]:
    if not selected_gaussian_ids:
        return []

    selected_ids_np = np.asarray(selected_gaussian_ids, dtype=np.int64)
    selected_centers = gaussian_centers[selected_ids_np]
    nearest_vertices = _vertex_k_nearest(proxy.vertices_xyz, selected_centers, k=8)

    per_view_pixels: Dict[str, np.ndarray] = {}
    per_view_in_frame: Dict[str, np.ndarray] = {}
    per_view_in_mask: Dict[str, np.ndarray] = {}
    for view in matched_views:
        key = _view_key(view)
        pixels, depths = project_world_points(view["camera"], selected_centers)
        width = int(round(_scalar_from_attr(view["camera"], "width")))
        height = int(round(_scalar_from_attr(view["camera"], "height")))
        in_frame = (
            (depths > 0.0)
            & (pixels[:, 0] >= 0.0)
            & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0.0)
            & (pixels[:, 1] < height)
        )
        inside_mask = np.zeros_like(in_frame, dtype=bool)
        mask = face_masks_by_view_key.get(key)
        if mask is not None:
            for local_idx in np.where(in_frame)[0]:
                x = min(max(int(round(float(pixels[local_idx, 0]))), 0), mask.shape[1] - 1)
                y = min(max(int(round(float(pixels[local_idx, 1]))), 0), mask.shape[0] - 1)
                inside_mask[local_idx] = bool(mask[y, x] > 0)
        per_view_pixels[key] = pixels
        per_view_in_frame[key] = in_frame
        per_view_in_mask[key] = inside_mask

    records: List[CanonicalGaussianRecord] = []
    total_views = max(len(matched_views), 1)
    for local_idx, gaussian_id in enumerate(selected_ids_np):
        candidate_faces: set[int] = set()
        for vertex_index in nearest_vertices[local_idx]:
            candidate_faces.update(proxy.vertex_to_face_indices[int(vertex_index)])
        if not candidate_faces:
            continue

        best_face: Optional[int] = None
        best_bary: Optional[np.ndarray] = None
        best_distance = float("inf")
        point = selected_centers[local_idx]
        for face_index in sorted(candidate_faces):
            tri_vertices = proxy.vertices_xyz[proxy.faces_vertex[int(face_index)]].astype(np.float32)
            closest, bary = _closest_point_barycentric(point.astype(np.float32), tri_vertices)
            dist = float(np.linalg.norm(point - closest))
            if dist < best_distance:
                best_distance = dist
                best_face = int(face_index)
                best_bary = bary.astype(np.float32)

        if best_face is None or best_bary is None:
            continue

        tri_uv = proxy.uv_coords[proxy.faces_uv[int(best_face)]].astype(np.float32)
        canonical_uv_norm = best_bary @ tri_uv
        canonical_uv = uv_to_canvas_coords(canonical_uv_norm[None, :], texture_shape)[0]
        per_view_uv: Dict[str, Optional[List[float]]] = {}
        per_view_visible: Dict[str, bool] = {}
        per_view_inside_mask: Dict[str, bool] = {}
        support_view_keys: List[str] = []
        source_views: List[str] = []
        support_count = 0
        canonical_depth: Optional[float] = None

        for view in matched_views:
            key = _view_key(view)
            visible = bool(per_view_in_frame[key][local_idx])
            per_view_visible[key] = visible
            per_view_uv[key] = (
                [float(per_view_pixels[key][local_idx, 0]), float(per_view_pixels[key][local_idx, 1])] if visible else None
            )
            inside_mask = bool(per_view_in_mask[key][local_idx])
            per_view_inside_mask[key] = inside_mask
            if inside_mask:
                support_count += 1
                support_view_keys.append(key)
                source_views.append(key)

        records.append(
            CanonicalGaussianRecord(
                gaussian_id=int(gaussian_id),
                position_xyz=point.astype(np.float32).tolist(),
                canonical_uv=canonical_uv.astype(np.float32).tolist(),
                canonical_depth=canonical_depth,
                canonical_visible=True,
                canonical_color=[0.0, 0.0, 0.0],
                support_count=int(support_count),
                support_view_keys=support_view_keys,
                per_view_uv=per_view_uv,
                per_view_visible=per_view_visible,
                per_view_inside_mask=per_view_inside_mask,
                canonical_backend="uv_mesh",
                canonical_weight=float(max(best_distance, 0.0)),
                canonical_source_views=source_views,
                canonical_support_confidence=float(support_count / total_views),
                mesh_face_index=int(best_face),
                mesh_barycentric=best_bary.astype(np.float32).tolist(),
            )
        )
    return records
