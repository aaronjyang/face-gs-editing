"""Convert gsplat depth into ControlNet conditioning images.

ControlNet has two relevant variants for face geometry:

* **Depth** (lllyasviel ``control_v11f1p_sd15_depth`` and the diffusers
  community ``controlnet-depth-sdxl-1.0`` port) wants a uint8 RGB image
  where near = bright, far = dark. The official MiDaS-based normalization
  is per-image (min/max within the visible region), and lllyasviel's
  pre-processor zero-fills background.

* **NormalBAE** (lllyasviel ``control_v11p_sd15_normalbae``) wants a
  uint8 RGB encoding of a unit normal in camera space:
  ``rgb = (n * 0.5 + 0.5) * 255``. Background should be neutral (0).

We derive both directly from the gsplat depth output so we do not need
a separate MiDaS/BAE network: the geometry signal is already exact,
which is the whole reason ControlNet is useful here in the first place.

The functions all operate on per-crop arrays so each anchor view gets a
locally normalized depth (otherwise the foreground stays near-uniform
white and the model has nothing to lock onto).
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from src.ns.render_helpers import render_view


def render_rgb_depth_alpha(pipeline: Any, camera: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render a view and return ``(rgb_uint8[H,W,3], depth[H,W], alpha[H,W])``.

    Both depth and alpha are float32 numpy arrays. ``alpha`` is the
    accumulation channel from gsplat (0..1); pixels with alpha near zero
    have no Gaussian coverage and should be treated as background.

    Raises ``RuntimeError`` if the pipeline does not expose ``depth``.
    """
    rendered = render_view(pipeline, camera)
    rgb = rendered["rgb"]
    if rgb.dtype != np.uint8:
        if rgb.max() <= 1.0:
            rgb = (rgb * 255).clip(0, 255).astype(np.uint8)
        else:
            rgb = rgb.clip(0, 255).astype(np.uint8)
    if "depth" not in rendered:
        raise RuntimeError(
            "Pipeline.render_view did not return a 'depth' channel; "
            "ControlNet backends require depth output."
        )
    depth = np.asarray(rendered["depth"], dtype=np.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise RuntimeError(f"Unexpected depth shape {depth.shape}; expected HxW or HxWx1.")

    if "accumulation" in rendered:
        alpha = np.asarray(rendered["accumulation"], dtype=np.float32)
    elif "alpha" in rendered:
        alpha = np.asarray(rendered["alpha"], dtype=np.float32)
    else:
        # Fallback: assume any positive depth pixel is foreground.
        alpha = (depth > 0).astype(np.float32)
    if alpha.ndim == 3 and alpha.shape[-1] == 1:
        alpha = alpha[..., 0]
    return rgb, depth, alpha


def depth_to_uint8(
    depth_2d: np.ndarray,
    alpha_2d: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per-image normalized depth -> 3-channel uint8.

    Args:
        depth_2d: ``[H, W]`` float32 depth in any consistent linear unit.
        alpha_2d: optional ``[H, W]`` float in [0, 1] for the visible/
            foreground mask. Pixels with alpha <= 0 are forced to 0
            (matches lllyasviel's preprocess: background = far/black).

    Returns:
        ``[H, W, 3]`` uint8 with near = 255, far = 0, background = 0.
    """
    if depth_2d.ndim != 2:
        raise ValueError(f"depth_2d must be 2D, got shape {depth_2d.shape}.")
    if alpha_2d is not None and alpha_2d.shape != depth_2d.shape:
        raise ValueError(
            f"alpha_2d shape {alpha_2d.shape} must match depth_2d {depth_2d.shape}."
        )
    depth = depth_2d.astype(np.float32)
    if alpha_2d is not None:
        fg_mask = (alpha_2d > 1e-3) & np.isfinite(depth) & (depth > 0.0)
    else:
        fg_mask = np.isfinite(depth) & (depth > 0.0)

    if not np.any(fg_mask):
        return np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)

    fg = depth[fg_mask]
    near = float(np.min(fg))
    far = float(np.max(fg))
    if far - near < 1e-8:
        far = near + 1e-8
    norm = np.zeros_like(depth, dtype=np.float32)
    # Near surfaces map to 1.0 (white), far surfaces map to 0.0 (black).
    norm[fg_mask] = 1.0 - (depth[fg_mask] - near) / (far - near)
    norm = np.clip(norm, 0.0, 1.0)
    out_u8 = (norm * 255.0 + 0.5).astype(np.uint8)
    return np.stack([out_u8, out_u8, out_u8], axis=-1)


def depth_to_normal_rgb(
    depth_2d: np.ndarray,
    K: np.ndarray,
    alpha_2d: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Analytical surface normals from depth -> NormalBAE-format RGB.

    Approach:
      1. Back-project every pixel ``(u, v)`` with depth ``d`` to camera-
         frame 3D point ``X = K^{-1} * (u, v, 1) * d``.
      2. Estimate tangents via finite differences in x and y.
      3. Cross-product gives the unnormalized normal in camera space.
      4. Encode unit normal as ``rgb = (n * 0.5 + 0.5) * 255`` (uint8).

    Args:
        depth_2d: ``[H, W]`` float32 depth (linear units).
        K: ``[3, 3]`` numpy intrinsics (fx, fy, cx, cy).
        alpha_2d: optional foreground mask. Pixels with alpha <= 0 are
            zeroed in the output.

    Returns:
        ``[H, W, 3]`` uint8 normal map. NormalBAE's training convention
        is the diffusers / Nerfstudio one (camera-frame), which is what
        we deliver.
    """
    if depth_2d.ndim != 2:
        raise ValueError(f"depth_2d must be 2D, got shape {depth_2d.shape}.")
    if K.shape != (3, 3):
        raise ValueError(f"K must be 3x3, got {K.shape}.")
    h, w = depth_2d.shape
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"K has nonpositive focal length: fx={fx}, fy={fy}.")

    depth = depth_2d.astype(np.float32)
    if alpha_2d is not None:
        if alpha_2d.shape != depth_2d.shape:
            raise ValueError(
                f"alpha_2d shape {alpha_2d.shape} must match depth_2d {depth_2d.shape}."
            )
        fg = (alpha_2d > 1e-3) & np.isfinite(depth) & (depth > 0.0)
    else:
        fg = np.isfinite(depth) & (depth > 0.0)

    # Back-project to camera-frame XYZ.
    us = np.arange(w, dtype=np.float32)[None, :].repeat(h, axis=0)
    vs = np.arange(h, dtype=np.float32)[:, None].repeat(w, axis=1)
    z = np.where(fg, depth, 0.0)
    x = (us - cx) * z / fx
    y = (vs - cy) * z / fy

    # Finite difference along x (horizontal) and y (vertical).
    dx_x = np.zeros_like(x)
    dx_y = np.zeros_like(y)
    dx_z = np.zeros_like(z)
    dx_x[:, 1:-1] = x[:, 2:] - x[:, :-2]
    dx_y[:, 1:-1] = y[:, 2:] - y[:, :-2]
    dx_z[:, 1:-1] = z[:, 2:] - z[:, :-2]

    dy_x = np.zeros_like(x)
    dy_y = np.zeros_like(y)
    dy_z = np.zeros_like(z)
    dy_x[1:-1, :] = x[2:, :] - x[:-2, :]
    dy_y[1:-1, :] = y[2:, :] - y[:-2, :]
    dy_z[1:-1, :] = z[2:, :] - z[:-2, :]

    # Cross product (dy x dx) keeps normals pointing toward the camera
    # for left-handed image axes (y down, z into scene).
    nx = dy_y * dx_z - dy_z * dx_y
    ny = dy_z * dx_x - dy_x * dx_z
    nz = dy_x * dx_y - dy_y * dx_x

    # Normalize, but keep background as zero so the encoded RGB is the
    # neutral 0x808080 (half) at the encode step.
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx = nx / norm
    ny = ny / norm
    nz = nz / norm

    # Force normals to point toward the camera (negative z in our frame).
    flip = (nz > 0).astype(np.float32) * -2.0 + 1.0
    nx *= flip
    ny *= flip
    nz *= flip

    # Background and finite-diff borders: leave as zero (=> encoded gray).
    bad = ~fg
    bad[:1, :] = True
    bad[-1:, :] = True
    bad[:, :1] = True
    bad[:, -1:] = True
    nx[bad] = 0.0
    ny[bad] = 0.0
    nz[bad] = 0.0

    n_stack = np.stack([nx, ny, nz], axis=-1)
    encoded = (n_stack * 0.5 + 0.5) * 255.0
    encoded = np.clip(encoded, 0.0, 255.0).astype(np.uint8)
    # Force absolute background pixels to pure black so ControlNet sees
    # "no signal" in regions outside the rendered face.
    if alpha_2d is not None:
        bg = ~(alpha_2d > 1e-3)
        encoded[bg] = 0
    return encoded
