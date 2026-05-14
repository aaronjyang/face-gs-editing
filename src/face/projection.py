from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from src.face.types import ProjectedGaussian
from src.ns.gaussian_utils import load_gaussian_centers


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _scalar_from_attr(camera: Any, attr_name: str) -> float:
    value = getattr(camera, attr_name)
    array = _to_numpy(value)
    return float(array.reshape(-1)[0])


def _camera_to_world(camera: Any) -> np.ndarray:
    pose = _to_numpy(getattr(camera, "camera_to_worlds"))
    if pose.ndim == 3:
        pose = pose[0]
    if pose.shape == (4, 4):
        return pose
    if pose.shape != (3, 4):
        raise ValueError(f"Unsupported camera_to_world shape {pose.shape}.")
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :4] = pose
    return matrix


def camera_to_world_matrix(camera: Any) -> np.ndarray:
    """Return the camera-to-world transform as a 4x4 numpy array."""
    return _camera_to_world(camera)


def world_to_camera_matrix(camera: Any) -> np.ndarray:
    """Return the world-to-camera transform as a 4x4 numpy array."""
    return np.linalg.inv(_camera_to_world(camera)).astype(np.float32)


def camera_intrinsics_matrix(camera: Any) -> np.ndarray:
    """Return the 3x3 pinhole intrinsics matrix for a Nerfstudio camera."""
    fx = _scalar_from_attr(camera, "fx")
    fy = _scalar_from_attr(camera, "fy")
    cx = _scalar_from_attr(camera, "cx")
    cy = _scalar_from_attr(camera, "cy")
    return np.asarray(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def gsplat_viewmat(camera: Any) -> np.ndarray:
    """Return the world-to-camera matrix in gsplat's axis convention."""
    c2w = _camera_to_world(camera).astype(np.float32)
    rotation = c2w[:3, :3].copy()
    translation = c2w[:3, 3:4].copy()
    rotation = rotation * np.asarray([[1.0, -1.0, -1.0]], dtype=np.float32)
    rotation_inv = rotation.T
    translation_inv = -rotation_inv @ translation
    viewmat = np.zeros((4, 4), dtype=np.float32)
    viewmat[3, 3] = 1.0
    viewmat[:3, :3] = rotation_inv
    viewmat[:3, 3:4] = translation_inv
    return viewmat


def _to_torch(value: Any, device: Any, dtype: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(value, device=device, dtype=dtype)


def extract_gaussian_centers(pipeline: Any) -> np.ndarray:
    return load_gaussian_centers(pipeline)


def project_world_points(camera: Any, points_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    world_to_camera = world_to_camera_matrix(camera)

    world_h = np.concatenate([points_world, np.ones((points_world.shape[0], 1), dtype=points_world.dtype)], axis=1)
    camera_h = (world_to_camera @ world_h.T).T
    camera_xyz = camera_h[:, :3]

    fx = _scalar_from_attr(camera, "fx")
    fy = _scalar_from_attr(camera, "fy")
    cx = _scalar_from_attr(camera, "cx")
    cy = _scalar_from_attr(camera, "cy")

    # Nerfstudio stores c2w in OpenGL convention: camera looks down -Z, Y up.
    # Forward depth is -Z; image y is flipped relative to camera Y.
    z = -camera_xyz[:, 2]
    x = fx * (camera_xyz[:, 0] / z) + cx
    y = fy * (-camera_xyz[:, 1] / z) + cy
    return np.stack([x, y], axis=1), z


def project_gaussian_splats(
    camera: Any,
    means: Any,
    quats: Any,
    scales: Any,
    opacities: Optional[Any] = None,
) -> dict:
    """Project 3D Gaussian splats into one camera using gsplat.

    Args:
        camera: Nerfstudio camera object.
        means: world-space Gaussian centers shaped ``[N, 3]``.
        quats: Gaussian quaternions shaped ``[N, 4]``.
        scales: positive Gaussian scales shaped ``[N, 3]``.
        opacities: optional raw opacity logits shaped ``[N]`` or ``[N, 1]``.

    Returns:
        Dict with projected ``radii``, ``means2d``, ``depths``, ``conics``,
        ``opacities`` and a boolean ``valid`` mask, all as numpy arrays.
    """
    import gsplat
    import torch

    means_t = means if isinstance(means, torch.Tensor) else torch.as_tensor(means)
    device = means_t.device
    dtype = means_t.dtype

    quats_t = _to_torch(quats, device=device, dtype=dtype)
    scales_t = _to_torch(scales, device=device, dtype=dtype)

    viewmats = _to_torch(gsplat_viewmat(camera)[None, ...], device=device, dtype=dtype)
    Ks = _to_torch(camera_intrinsics_matrix(camera)[None, ...], device=device, dtype=dtype)
    width = int(round(_scalar_from_attr(camera, "width")))
    height = int(round(_scalar_from_attr(camera, "height")))

    radii, means2d, depths, conics, compensations = gsplat.fully_fused_projection(
        means=means_t,
        covars=None,
        quats=quats_t,
        scales=scales_t,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        packed=False,
        calc_compensations=False,
        camera_model="pinhole",
    )

    valid = radii[0] > 0
    result = {
        "radii": _to_numpy(radii[0]).astype(np.float32),
        "means2d": _to_numpy(means2d[0]).astype(np.float32),
        "depths": _to_numpy(depths[0]).astype(np.float32),
        "conics": _to_numpy(conics[0]).astype(np.float32),
        "valid": _to_numpy(valid).astype(bool),
    }
    if opacities is not None:
        opacity_t = _to_torch(opacities, device=device, dtype=dtype).reshape(-1)
        opacity_values = torch.sigmoid(opacity_t)
        if compensations is not None:
            opacity_values = opacity_values * compensations[0]
        result["opacities"] = _to_numpy(opacity_values).astype(np.float32)
    else:
        result["opacities"] = np.ones((result["radii"].shape[0],), dtype=np.float32)
    return result


def project_gaussians(
    camera: Any,
    gaussian_centers: np.ndarray,
    depth_map: Optional[np.ndarray] = None,
    depth_tolerance: float = 0.05,
    depth_bias: float = 0.01,
    depth_window_radius: int = 1,
) -> List[ProjectedGaussian]:
    width = int(round(_scalar_from_attr(camera, "width")))
    height = int(round(_scalar_from_attr(camera, "height")))
    pixels, depths = project_world_points(camera, gaussian_centers)

    depth_values: Optional[np.ndarray] = None
    if depth_map is not None:
        depth_values = _to_numpy(depth_map)
        if depth_values.ndim == 3:
            depth_values = depth_values[..., 0]

    projections: List[ProjectedGaussian] = []
    for gaussian_id, (pixel, depth) in enumerate(zip(pixels, depths)):
        x, y = float(pixel[0]), float(pixel[1])
        positive_depth = bool(depth > 0.0)
        in_frame = bool(positive_depth and 0.0 <= x < width and 0.0 <= y < height)
        reference_depth = None
        depth_consistent = positive_depth
        if in_frame and depth_values is not None:
            xi = min(max(int(round(x)), 0), width - 1)
            yi = min(max(int(round(y)), 0), height - 1)
            window_radius = max(0, int(depth_window_radius))
            x0 = max(0, xi - window_radius)
            x1 = min(width, xi + window_radius + 1)
            y0 = max(0, yi - window_radius)
            y1 = min(height, yi + window_radius + 1)
            window = depth_values[y0:y1, x0:x1]
            positive_window = window[window > 0.0]
            if positive_window.size > 0:
                reference_depth = float(np.median(positive_window))
                tolerance = max(depth_bias, abs(reference_depth) * depth_tolerance)
                nearest_delta = float(np.min(np.abs(positive_window - float(depth))))
                depth_consistent = bool(nearest_delta <= tolerance)
            else:
                depth_consistent = False
        projections.append(
            ProjectedGaussian(
                gaussian_id=gaussian_id,
                pixel_xy=[x, y],
                depth=float(depth),
                reference_depth=reference_depth,
                in_frame=in_frame,
                positive_depth=positive_depth,
                depth_consistent=depth_consistent,
            )
        )
    return projections
