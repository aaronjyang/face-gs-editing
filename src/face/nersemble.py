"""
NeRSemble v2 helpers: color-corrected frames, calibration → Nerfstudio `transforms.json`,
and `scene_manifest.json` aligned with `src.face.dataset.load_face_scene_manifest`.

Requires the `nersemble_data` package (and its dependencies, including `dreifus`) when
using `NeRSembleParticipantDataManager` wrappers. Pure NumPy export utilities work
without those imports for tests and offline use.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

_OPENCV_TO_NERFSTUDIO_CAMERA_FLIP = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def w2c_opencv_to_c2w_nerfstudio(w2c_opencv: np.ndarray) -> np.ndarray:
    """
    Convert a 4×4 OpenCV world-to-camera matrix into a 4×4 camera-to-world matrix
    suitable for Nerfstudio-style `transform_matrix` (OpenGL camera convention).

    NeRSemble documents `world_2_cam` as W2C in OpenCV camera coordinates; Nerfstudio
    expects c2w with Y up and camera looking down -Z.
    """
    w2c = np.asarray(w2c_opencv, dtype=np.float64)
    if w2c.shape != (4, 4):
        raise ValueError(f"Expected 4x4 w2c matrix, got shape {w2c.shape}")
    c2w_cv = np.linalg.inv(w2c)
    return c2w_cv @ _OPENCV_TO_NERFSTUDIO_CAMERA_FLIP


def intrinsics_matrix_to_nerfstudio_params(
    k: np.ndarray,
    width: int,
    height: int,
    aabb_scale: int = 16,
) -> Dict[str, Union[float, int]]:
    """Build top-level Nerfstudio `transforms.json` scalar fields from a 3×3 K matrix."""
    k = np.asarray(k, dtype=np.float64)
    if k.shape != (3, 3):
        raise ValueError(f"Expected 3x3 intrinsics, got shape {k.shape}")
    fl_x = float(k[0, 0])
    fl_y = float(k[1, 1])
    cx = float(k[0, 2])
    cy = float(k[1, 2])
    return {
        "fl_x": fl_x,
        "fl_y": fl_y,
        "cx": cx,
        "cy": cy,
        "w": int(width),
        "h": int(height),
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "aabb_scale": int(aabb_scale),
    }


def normalize_serials_for_export(serials: Sequence[str]) -> List[str]:
    """Deterministic camera ordering: sorted string order."""
    return sorted(str(s) for s in serials)


def image_basename_for_timestep(serial: str, timestep: int) -> str:
    """Basename used for exported PNGs (unique per camera × timestep)."""
    return f"frame_{int(timestep):06d}_cam_{serial}.png"


def relative_image_path_for_export(serial: str, timestep: int, images_subdir: str = "images") -> str:
    """POSIX-style relative path from dataset root (for manifest / transforms)."""
    return f"{images_subdir.rstrip('/')}/{image_basename_for_timestep(serial, timestep)}"


def build_transforms_json_dict(
    w2c_by_serial: Mapping[str, np.ndarray],
    k: np.ndarray,
    width: int,
    height: int,
    timestep: int,
    images_subdir: str = "images",
    serials: Optional[Sequence[str]] = None,
    aabb_scale: int = 16,
) -> Dict[str, Any]:
    """
    Assemble a full `transforms.json`-compatible dict for one static timestep.

    `w2c_by_serial` maps camera serial strings to 4×4 OpenCV world-to-camera matrices.
    """
    ordered = normalize_serials_for_export(serials if serials is not None else list(w2c_by_serial.keys()))
    for s in ordered:
        if s not in w2c_by_serial:
            raise KeyError(f"Missing w2c for camera serial {s!r}")

    top = intrinsics_matrix_to_nerfstudio_params(k, width, height, aabb_scale=aabb_scale)
    frames: List[Dict[str, Any]] = []
    for serial in ordered:
        c2w = w2c_opencv_to_c2w_nerfstudio(w2c_by_serial[serial])
        rel = relative_image_path_for_export(serial, timestep, images_subdir=images_subdir)
        frames.append(
            {
                "file_path": f"./{rel}",
                "transform_matrix": c2w.tolist(),
            }
        )
    top["frames"] = frames
    return top


def build_scene_manifest_dict(
    *,
    subject_id: str,
    capture_id: str,
    timestep: int,
    camera_serials: Sequence[str],
    raw_image_root: Union[str, Path],
    images_subdir: str = "images",
    mesh_path: Optional[Union[str, Path]] = None,
    notes: str = "",
) -> Dict[str, Any]:
    """
    Build a JSON-serializable dict matching `FaceSceneManifest` / README schema.

    `camera_ids` are NeRSemble camera serials; `image_filenames` align in the same order.
    """
    ordered = normalize_serials_for_export(camera_serials)
    image_filenames = [relative_image_path_for_export(s, timestep, images_subdir=images_subdir) for s in ordered]
    manifest: Dict[str, Any] = {
        "dataset": "nersemble_v2",
        "subject_id": subject_id,
        "capture_id": capture_id,
        "frame_id": f"{int(timestep):06d}",
        "camera_ids": ordered,
        "raw_image_root": str(Path(raw_image_root).as_posix()),
        "image_filenames": image_filenames,
        "mesh_path": None if mesh_path is None else str(Path(mesh_path).as_posix()),
        "notes": notes,
    }
    return manifest


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
        f.write("\n")


def require_nersemble_data() -> Any:
    try:
        from nersemble_data.data.nersemble_data import NeRSembleParticipantDataManager
    except ImportError as e:  # pragma: no cover - exercised when package missing
        raise ImportError(
            "NeRSemble export with live data requires `nersemble_data`. "
            "Install with: pip install nersemble-data"
        ) from e
    return NeRSembleParticipantDataManager


def load_w2c_and_k_from_calibration(camera_calibration: Any) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    From `NeRSembleParticipantDataManager.load_camera_calibration()`, extract
    serial → 4×4 w2c (OpenCV) numpy and the shared 3×3 intrinsics matrix.
    """
    world_2_cam = camera_calibration.world_2_cam
    intrinsics = camera_calibration.intrinsics
    k = np.asarray(intrinsics, dtype=np.float64)
    w2c: Dict[str, np.ndarray] = {}
    for serial, pose in world_2_cam.items():
        w2c[str(serial)] = np.asarray(pose, dtype=np.float64)
    return w2c, k


def image_shape_from_array(image: np.ndarray) -> Tuple[int, int]:
    """Return (height, width) for an H×W×C or H×W image array."""
    if image.ndim < 2:
        raise ValueError(f"Expected image array with ndim>=2, got shape {image.shape}")
    h, w = int(image.shape[0]), int(image.shape[1])
    return h, w


def _read_alignment_sidecar(mesh_path: Path) -> Optional[Tuple[np.ndarray, float]]:
    """Read a VHAP-emitted ``<mesh>.alignment.json`` sidecar if present.

    Returns the 4x4 alignment matrix (in homogeneous coordinates) and the
    scalar scale factor, or ``None`` if no sidecar exists.

    The alignment sidecar records the rigid transform + scale that was
    applied to the *source* mesh to align it to the dataparser-transformed
    scene space of a Splatfacto run (see VHAP postprocessing). When the
    sampled OBJ is already in dataparser-transformed scene space, callers
    must un-apply ``T·s`` before writing the PLY so that nerfstudio's
    own application of ``T·s`` (in ``Nerfstudio._load_3D_points``) lands
    the points where the cameras actually look.
    """
    sidecar = mesh_path.with_name(mesh_path.name + ".alignment.json")
    if not sidecar.is_file():
        return None
    try:
        with sidecar.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, ValueError):
        return None
    transform = payload.get("transform")
    scale = payload.get("scale")
    if transform is None or scale is None:
        return None
    arr = np.asarray(transform, dtype=np.float64)
    if arr.shape == (3, 4):
        T = np.eye(4, dtype=np.float64)
        T[:3, :4] = arr
    elif arr.shape == (4, 4):
        T = arr.astype(np.float64)
    else:
        return None
    return T, float(scale)


def _sample_mesh_surface_ply(
    mesh_path: Path,
    ply_out: Path,
    *,
    n_samples: int = 100_000,
    seed: int = 42,
    inverse_alignment: Optional[Tuple[np.ndarray, float]] = None,
) -> int:
    """Area-weighted surface sample of an OBJ mesh, written as a binary PLY.

    Splatfacto/gsplat strongly benefits from a non-random initialization
    (see https://docs.nerf.studio/nerfology/methods/splat.html, "Data"
    section: gaussian splatting works much better if you initialize it
    from pre-existing geometry). For NeRSemble + VHAP we already have a
    FLAME-aligned head mesh in world coordinates, so the cleanest seed
    is a uniform area sample of its surface. Colors are written as a
    neutral gray; splatfacto optimizes them anyway.

    The PLY must end up in the **raw ``transforms.json`` frame**, because
    nerfstudio's ``Nerfstudio._load_3D_points`` re-applies the dataparser
    ``T·s`` transform to whatever PLY it loads. VHAP produces
    ``*_facegs_aligned.obj`` files that are already pre-multiplied by
    ``T·s`` (see the ``alignment.json`` sidecar). Sampling those vertices
    verbatim would double-transform the points and place them outside
    every camera frustum. When ``inverse_alignment`` is provided, we
    un-apply ``T·s`` to each sample before writing the PLY, so that
    nerfstudio's downstream application of ``T·s`` lands the points
    exactly where they belong.

    Returns the number of points written. The PLY layout matches what
    nerfstudio's ``Nerfstudio._load_3D_points`` expects (open3d-readable
    point cloud with positions and per-point RGB).
    """
    from src.face.mesh_proxy import _load_obj_surface_proxy

    proxy = _load_obj_surface_proxy(Path(mesh_path))
    vertices = np.asarray(proxy.vertices_xyz, dtype=np.float32)
    faces = np.asarray(proxy.faces_vertex, dtype=np.int64)

    if faces.shape[0] == 0 or vertices.shape[0] == 0:
        return 0

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total = float(areas.sum())
    if total <= 0.0:
        return 0
    probs = areas / total

    rng = np.random.default_rng(int(seed))
    face_idx = rng.choice(faces.shape[0], size=int(n_samples), p=probs)
    r1 = rng.random(int(n_samples))
    r2 = rng.random(int(n_samples))
    s_root = np.sqrt(r1)
    bary = np.stack([1.0 - s_root, s_root * (1.0 - r2), s_root * r2], axis=-1)

    samples = (
        bary[:, 0:1] * v0[face_idx]
        + bary[:, 1:2] * v1[face_idx]
        + bary[:, 2:3] * v2[face_idx]
    ).astype(np.float32)

    if inverse_alignment is not None:
        T_align, scale = inverse_alignment
        samples64 = samples.astype(np.float64) / float(scale)
        homog = np.concatenate(
            [samples64, np.ones((samples64.shape[0], 1), dtype=np.float64)],
            axis=1,
        )
        T_inv = np.linalg.inv(T_align)
        samples = (homog @ T_inv.T)[:, :3].astype(np.float32)

    record = np.zeros(
        int(n_samples),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    record["x"] = samples[:, 0]
    record["y"] = samples[:, 1]
    record["z"] = samples[:, 2]
    record["red"] = 128
    record["green"] = 128
    record["blue"] = 128

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {int(n_samples)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    ply_out.parent.mkdir(parents=True, exist_ok=True)
    with ply_out.open("wb") as f:
        f.write(header)
        f.write(record.tobytes())
    return int(n_samples)


def prepare_static_scene_slice(
    *,
    nersemble_folder: Union[str, Path],
    participant_id: int,
    sequence_name: str,
    camera_serials: Sequence[str],
    timestep: int,
    outdir: Union[str, Path],
    apply_color_correction: bool = True,
    images_subdir: str = "images",
    aabb_scale: int = 16,
    subject_id: Optional[str] = None,
    capture_id: Optional[str] = None,
    mesh_path: Optional[Union[str, Path]] = None,
    notes: str = "",
    mesh_ply_init: bool = True,
    mesh_ply_samples: int = 100_000,
    mesh_ply_seed: int = 42,
) -> Tuple[Path, Path]:
    """
    Export one timestep from selected cameras: PNGs, `transforms.json`, `scene_manifest.json`.

    Returns paths (transforms_path, manifest_path).
    """
    NeRSembleParticipantDataManager = require_nersemble_data()
    root = Path(nersemble_folder)
    out = Path(outdir)
    img_dir = out / images_subdir
    img_dir.mkdir(parents=True, exist_ok=True)

    dm = NeRSembleParticipantDataManager(str(root), int(participant_id))
    cal = dm.load_camera_calibration()
    w2c_by_serial, k = load_w2c_and_k_from_calibration(cal)
    ordered = normalize_serials_for_export(camera_serials)

    # Infer resolution from first loaded frame
    first = dm.load_image(
        sequence_name,
        ordered[0],
        int(timestep),
        as_uint8=True,
        apply_color_correction=bool(apply_color_correction),
    )
    h, w = image_shape_from_array(first)

    from PIL import Image

    for serial in ordered:
        arr = dm.load_image(
            sequence_name,
            serial,
            int(timestep),
            as_uint8=True,
            apply_color_correction=bool(apply_color_correction),
        )
        if image_shape_from_array(arr) != (h, w):
            raise ValueError(f"Image size mismatch for camera {serial}: {arr.shape} vs {(h, w)}")
        name = image_basename_for_timestep(serial, int(timestep))
        Image.fromarray(arr).save(img_dir / name)

    transforms = build_transforms_json_dict(
        w2c_by_serial,
        k,
        w,
        h,
        int(timestep),
        images_subdir=images_subdir,
        serials=ordered,
        aabb_scale=aabb_scale,
    )
    subj = subject_id if subject_id is not None else f"participant_{int(participant_id):03d}"
    cap = capture_id if capture_id is not None else sequence_name
    manifest = build_scene_manifest_dict(
        subject_id=subj,
        capture_id=cap,
        timestep=int(timestep),
        camera_serials=ordered,
        raw_image_root=out,
        images_subdir=images_subdir,
        mesh_path=mesh_path,
        notes=notes,
    )

    if mesh_ply_init and mesh_path is not None:
        mp = Path(mesh_path)
        if mp.is_file():
            ply_rel = "sparse_pc.ply"
            inverse_alignment = _read_alignment_sidecar(mp)
            n_written = _sample_mesh_surface_ply(
                mp,
                out / ply_rel,
                n_samples=int(mesh_ply_samples),
                seed=int(mesh_ply_seed),
                inverse_alignment=inverse_alignment,
            )
            if n_written > 0:
                transforms["ply_file_path"] = ply_rel

    transforms_path = out / "transforms.json"
    manifest_path = out / "scene_manifest.json"
    write_json(transforms_path, transforms)
    write_json(manifest_path, manifest)
    return transforms_path, manifest_path


def list_participants(nersemble_folder: Union[str, Path]) -> List[int]:
    require_nersemble_data()
    from nersemble_data.data.nersemble_data import NeRSembleDataManager

    dm = NeRSembleDataManager(str(Path(nersemble_folder)))
    return sorted(dm.list_participants())


def list_sequences_for_participant(nersemble_folder: Union[str, Path], participant_id: int) -> List[str]:
    NeRSembleParticipantDataManager = require_nersemble_data()
    dm = NeRSembleParticipantDataManager(str(Path(nersemble_folder)), int(participant_id))
    return sorted(dm.list_sequences())


def list_cameras_for_sequence(
    nersemble_folder: Union[str, Path], participant_id: int, sequence_name: str
) -> List[str]:
    NeRSembleParticipantDataManager = require_nersemble_data()
    dm = NeRSembleParticipantDataManager(str(Path(nersemble_folder)), int(participant_id))
    return normalize_serials_for_export(dm.list_cameras(sequence_name))
