from __future__ import annotations
"""Mesh-native UV part atlas for FaceGS.

Loads per-vertex FLAME part labels from `FLAME_masks.pkl`, derives a few
anatomical parts that FLAME does not ship (cheeks/temples/under_eye/chin/
central_forehead), and rasterizes each per-vertex membership into UV space
via barycentric interpolation over the `FaceSurfaceProxy` UV triangles.

The per-vertex -> UV rasterization relies on a precomputed face-index and
barycentric cache over the UV triangles, built once per proxy/texture shape.
"""

from dataclasses import dataclass
from pathlib import Path
from pickle import load as pickle_load
from typing import Dict, Mapping, Sequence, Tuple

import cv2
import numpy as np

from src.face.mesh_proxy import FaceSurfaceProxy, uv_to_canvas_coords


PART_NAMES = (
    "face",
    "forehead",
    "central_forehead",
    "nose",
    "lips",
    "eye_region",
    "left_eye_region",
    "right_eye_region",
    "left_eyeball",
    "right_eyeball",
    "left_ear",
    "right_ear",
    "scalp",
    "neck",
    "boundary",
    "left_cheek",
    "right_cheek",
    "cheeks",
    "left_temple",
    "right_temple",
    "temples",
    "left_under_eye",
    "right_under_eye",
    "under_eye",
    "chin",
    "unstable_center",
)


@dataclass(frozen=True)
class FlamePartAtlas:
    texture_shape: Tuple[int, int]
    uv_parts: Dict[str, np.ndarray]          # name -> [H, W] float32 in [0, 1]
    face_index_map: np.ndarray               # [H, W] int32, -1 outside
    bary_map: np.ndarray                     # [H, W, 3] float32


def load_flame_vertex_groups(path: str | Path) -> Dict[str, np.ndarray]:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"FLAME_masks pickle does not exist: {path}")
    with path.open("rb") as f:
        payload = pickle_load(f, encoding="latin1")
    if not isinstance(payload, dict):
        raise ValueError(f"FLAME_masks pickle has unexpected payload type: {type(payload)}")
    return {str(name): np.asarray(indices, dtype=np.int64).ravel() for name, indices in payload.items()}


def _vertex_mask(indices: np.ndarray, num_vertices: int) -> np.ndarray:
    mask = np.zeros((num_vertices,), dtype=bool)
    if indices.size > 0:
        mask[indices.astype(np.int64)] = True
    return mask


def _build_uv_face_cache(
    proxy: FaceSurfaceProxy,
    texture_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterize every UV triangle once, recording face id and barycentric
    weights at each texel. The first triangle covering a texel wins (UV is
    assumed non-overlapping)."""
    height, width = int(texture_shape[0]), int(texture_shape[1])
    face_index_map = np.full((height, width), -1, dtype=np.int32)
    bary_map = np.zeros((height, width, 3), dtype=np.float32)

    uv_canvas = uv_to_canvas_coords(proxy.uv_coords, (height, width))

    for face_id in range(proxy.faces_uv.shape[0]):
        tri = uv_canvas[proxy.faces_uv[face_id]]
        xmin = max(int(np.floor(tri[:, 0].min())), 0)
        ymin = max(int(np.floor(tri[:, 1].min())), 0)
        xmax = min(int(np.ceil(tri[:, 0].max())) + 1, width)
        ymax = min(int(np.ceil(tri[:, 1].max())) + 1, height)
        if xmax <= xmin or ymax <= ymin:
            continue

        v0 = tri[1] - tri[0]
        v1 = tri[2] - tri[0]
        denom = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(denom) < 1e-8:
            continue
        inv_denom = 1.0 / denom

        ys, xs = np.mgrid[ymin:ymax, xmin:xmax]
        dx = xs - tri[0, 0]
        dy = ys - tri[0, 1]
        b1 = (dx * v1[1] - dy * v1[0]) * inv_denom
        b2 = (dy * v0[0] - dx * v0[1]) * inv_denom
        b0 = 1.0 - b1 - b2
        inside = (b0 >= -1e-4) & (b1 >= -1e-4) & (b2 >= -1e-4)
        free = face_index_map[ymin:ymax, xmin:xmax] < 0
        write = inside & free
        if not np.any(write):
            continue
        face_index_map[ymin:ymax, xmin:xmax][write] = face_id
        bary_map[ymin:ymax, xmin:xmax, 0][write] = b0[write]
        bary_map[ymin:ymax, xmin:xmax, 1][write] = b1[write]
        bary_map[ymin:ymax, xmin:xmax, 2][write] = b2[write]

    return face_index_map, bary_map


def rasterize_vertex_attribute_to_uv(
    proxy: FaceSurfaceProxy,
    vertex_values: np.ndarray,
    face_index_map: np.ndarray,
    bary_map: np.ndarray,
) -> np.ndarray:
    """Per-vertex scalar -> UV float map via barycentric interpolation."""
    height, width = face_index_map.shape
    out = np.zeros((height, width), dtype=np.float32)
    covered = face_index_map >= 0
    if not np.any(covered):
        return out
    face_ids = face_index_map[covered]
    tri_vertex_ids = proxy.faces_vertex[face_ids]              # [M, 3]
    tri_vals = vertex_values[tri_vertex_ids].astype(np.float32)
    w = bary_map[covered]                                      # [M, 3]
    out[covered] = np.einsum("mc,mc->m", w, tri_vals)
    return np.clip(out, 0.0, 1.0)


def _derive_anatomical_parts(
    raw_groups: Mapping[str, np.ndarray],
    vertices_xyz: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Return per-vertex boolean masks for cheeks/temples/under_eye/chin
    (including left/right variants), derived from FLAME vertex groups and
    mesh-space coordinates."""
    num_vertices = vertices_xyz.shape[0]

    def verts(name: str) -> np.ndarray:
        return _vertex_mask(raw_groups.get(name, np.zeros((0,), dtype=np.int64)), num_vertices)

    face = verts("face")
    forehead = verts("forehead")
    nose = verts("nose")
    lips = verts("lips")
    eye = verts("eye_region")
    left_eye_region = verts("left_eye_region")
    right_eye_region = verts("right_eye_region")
    boundary = verts("boundary")
    ears = verts("left_ear") | verts("right_ear")
    eyeballs = verts("left_eyeball") | verts("right_eyeball")

    residual = face & ~(forehead | nose | lips | eye | boundary | ears | eyeballs)

    # Anatomical side convention: +x direction of subject-left is whichever
    # sign the FLAME `left_eye_region` vertices predominantly have.
    left_eye_x = float(np.mean(vertices_xyz[left_eye_region, 0])) if np.any(left_eye_region) else 0.0
    right_eye_x = float(np.mean(vertices_xyz[right_eye_region, 0])) if np.any(right_eye_region) else 0.0
    anat_left_positive = left_eye_x >= right_eye_x

    # Mid-sagittal X (face's plane of bilateral symmetry). The mesh is not
    # guaranteed to be centered on world X=0 -- VHAP-aligned meshes for example
    # sit wherever the trained scene frame puts them. Estimate the midline from
    # the mesh itself, falling back through progressively coarser cues if the
    # preferred FLAME group is empty.
    if np.any(left_eye_region) and np.any(right_eye_region):
        midline_x = 0.5 * (left_eye_x + right_eye_x)
    elif np.any(nose):
        midline_x = float(np.mean(vertices_xyz[nose, 0]))
    elif np.any(face):
        midline_x = float(np.mean(vertices_xyz[face, 0]))
    else:
        midline_x = 0.0

    x_rel = vertices_xyz[:, 0] - midline_x

    subj_left = (x_rel >= 0.0) if anat_left_positive else (x_rel <= 0.0)
    subj_right = ~subj_left

    y_eye = float(np.mean(vertices_xyz[eye, 1])) if np.any(eye) else 0.0
    y_lips = float(np.mean(vertices_xyz[lips, 1])) if np.any(lips) else y_eye
    y_eye_lips_gap = max(abs(y_eye - y_lips), 1e-4)

    chin = residual & (vertices_xyz[:, 1] < y_lips - 0.15 * y_eye_lips_gap)

    is_below_forehead = vertices_xyz[:, 1] < y_eye + 0.25 * y_eye_lips_gap
    is_above_chin = vertices_xyz[:, 1] > y_lips - 0.15 * y_eye_lips_gap
    side_residual = residual & is_below_forehead & is_above_chin

    # Per-side temple threshold. The intent is "vertices laterally beyond the
    # eye region", but a single global `max|x_rel[eye]|` produces empty
    # temples on whichever subject side the residual mesh extends less far
    # than the eye -- a real condition on VHAP-aligned meshes whose face
    # boundary is asymmetric. We compute, per anatomical side, the smaller
    # of the same-side eye lateral extent and the same-side `side_residual`
    # lateral extent. This preserves the eye-width semantic on sides that
    # have genuine lateral margin beyond the eye, and falls back to the
    # outermost 15% of `side_residual` on sides that don't, guaranteeing
    # both temples populate whenever the side has any lateral residual at
    # all. Threshold only ever shrinks below `eye_x_extent * 0.85`, never
    # grows, so cheek vertices are never reclassified upward into temples.
    def _abs_max_x_rel(mask: np.ndarray) -> float:
        return float(np.max(np.abs(x_rel[mask]))) if np.any(mask) else 0.0

    def _per_side_temple_threshold(eye_mask: np.ndarray, sr_mask: np.ndarray) -> float:
        eye_ext = _abs_max_x_rel(eye_mask)
        sr_ext = _abs_max_x_rel(sr_mask)
        candidates = [c for c in (eye_ext, sr_ext) if c > 0.0]
        base = min(candidates) if candidates else 0.0
        return max(base * 0.85, 1e-4)

    left_temple_thr = _per_side_temple_threshold(eye & subj_left, side_residual & subj_left)
    right_temple_thr = _per_side_temple_threshold(eye & subj_right, side_residual & subj_right)

    left_temples_mask = side_residual & subj_left & (np.abs(x_rel) > left_temple_thr)
    right_temples_mask = side_residual & subj_right & (np.abs(x_rel) > right_temple_thr)
    temples = left_temples_mask | right_temples_mask

    under_eye = np.zeros(num_vertices, dtype=bool)
    remaining = side_residual & ~temples
    if np.any(remaining) and np.any(eye):
        eye_xyz = vertices_xyz[eye]
        rem_idx = np.where(remaining)[0]
        diffs = vertices_xyz[rem_idx][:, None, :] - eye_xyz[None, :, :]
        dists = np.sqrt(np.sum(diffs ** 2, axis=-1)).min(axis=1)
        near = dists < np.percentile(dists, 30)
        below = vertices_xyz[rem_idx, 1] < y_eye
        under_eye[rem_idx[near & below]] = True

    cheeks = side_residual & ~temples & ~under_eye

    forehead_x_extent = float(np.max(np.abs(x_rel[forehead]))) if np.any(forehead) else 0.0
    central_forehead = forehead & (np.abs(x_rel) < 0.35 * max(forehead_x_extent, 1e-4))

    return {
        "chin": chin,
        "central_forehead": central_forehead,
        "cheeks": cheeks,
        "left_cheek": cheeks & subj_left,
        "right_cheek": cheeks & subj_right,
        "temples": temples,
        "left_temple": temples & subj_left,
        "right_temple": temples & subj_right,
        "under_eye": under_eye,
        "left_under_eye": under_eye & subj_left,
        "right_under_eye": under_eye & subj_right,
    }


def _unstable_center_mask(raw_groups: Mapping[str, np.ndarray], num_vertices: int) -> np.ndarray:
    eyeballs = _vertex_mask(raw_groups.get("left_eyeball", np.zeros((0,), dtype=np.int64)), num_vertices)
    eyeballs |= _vertex_mask(raw_groups.get("right_eyeball", np.zeros((0,), dtype=np.int64)), num_vertices)
    return eyeballs


def build_flame_part_atlas(
    flame_masks_path: str | Path,
    proxy: FaceSurfaceProxy,
    texture_shape: Sequence[int],
) -> FlamePartAtlas:
    raw_groups = load_flame_vertex_groups(flame_masks_path)
    num_vertices = int(proxy.vertices_xyz.shape[0])
    max_index = int(max((int(arr.max()) if arr.size > 0 else -1) for arr in raw_groups.values()))
    if max_index >= num_vertices:
        raise ValueError(
            f"FLAME_masks.pkl references vertex index {max_index} but the mesh has only {num_vertices} vertices."
        )

    derived = _derive_anatomical_parts(raw_groups, proxy.vertices_xyz)
    derived["unstable_center"] = _unstable_center_mask(raw_groups, num_vertices)

    per_vertex: Dict[str, np.ndarray] = {}
    for name in PART_NAMES:
        if name in derived:
            mask = derived[name]
        else:
            mask = _vertex_mask(raw_groups.get(name, np.zeros((0,), dtype=np.int64)), num_vertices)
        per_vertex[name] = mask.astype(np.float32)

    face_index_map, bary_map = _build_uv_face_cache(proxy, (int(texture_shape[0]), int(texture_shape[1])))

    uv_parts: Dict[str, np.ndarray] = {}
    for name, values in per_vertex.items():
        uv_parts[name] = rasterize_vertex_attribute_to_uv(proxy, values, face_index_map, bary_map)

    return FlamePartAtlas(
        texture_shape=(int(texture_shape[0]), int(texture_shape[1])),
        uv_parts=uv_parts,
        face_index_map=face_index_map,
        bary_map=bary_map,
    )


def save_uv_part_png(part: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.clip(np.round(part * 65535.0), 0, 65535).astype(np.uint16)
    cv2.imwrite(str(path), encoded)


def load_uv_part_png(path: Path) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"UV part file not readable: {path}")
    return (raw.astype(np.float32) / 65535.0).astype(np.float32)
