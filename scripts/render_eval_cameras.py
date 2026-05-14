"""Render a fixed evaluation camera set before/after applying an edit sidecar.

Given a Nerfstudio splatfacto checkpoint and a persisted appearance edit
sidecar (``edited_appearance.pt`` from
:func:`src.ns.appearance_edit.persist_appearance_edits`), this script
renders an N=12 yaw-spread evaluation set from the training cameras:

  * ``cam_KK_before.png``  -- pre-edit RGB (sidecar not applied),
  * ``cam_KK_after.png``   -- post-edit RGB (sidecar features_dc /
                              features_rest applied in place),
  * ``cam_KK_mask.png``    -- 0/255 uint8 projection of the canonical
                              ``face_inclusive`` hard mask onto that
                              camera via the canonical surface proxy.

Plus two JSON sidecars:

  * ``eval_cameras.json``  -- per-camera ``image_idx``, ``yaw_deg``,
                              and 4x4 ``c2w`` matrix,
  * ``summary.json``       -- ``n_gaussians``, ``n_edited_gaussians``
                              (rows where ``||sidecar_fdc - orig_fdc||_2
                              > 1e-6``), and total ``render_seconds``.

The script never writes back to the checkpoint and always restores the
original ``features_dc`` / ``features_rest`` tensors before exiting, so
the pipeline is safe to reuse afterwards.

References
----------
- **Nerfstudio / splatfacto**: Tancik et al., *Nerfstudio: A Modular
  Framework for Neural Radiance Field Development*, SIGGRAPH 2023.
  https://arxiv.org/abs/2302.04264 — the loader uses
  :func:`src.ns.load_pipeline.load_ns_pipeline`.
- **3D Gaussian Splatting**: Kerbl et al., *3D Gaussian Splatting for
  Real-Time Radiance Field Rendering*, SIGGRAPH 2023.
  https://arxiv.org/abs/2308.04079 — splatfacto implements this within
  Nerfstudio; this script only reads trained parameters and renders.
- **Canonical mesh / FLAME UV**: see project ``artifacts`` and
  :mod:`src.face.mesh_proxy` (FLAME: Li et al., ACM TOG 2017;
  https://flame.is.tue.mpg.de/ ) — ``face_inclusive`` and mask projection
  follow :mod:`src.editing.runtime.region_masks` and
  :mod:`src.editing.runtime.view_to_uv`.
- **Sidecar format**: appearance edits persisted by
  :func:`src.ns.appearance_edit.persist_appearance_edits` (absolute
  ``features_dc`` / ``features_rest``, not deltas).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _select_eval_image_idxs(cameras: Any, n_cameras: int) -> List[int]:
    """Pick ``n_cameras`` image indices spread evenly across yaw.

    Yaw is computed from the camera-to-world rotation as
    ``atan2(c2w[0, 2], c2w[2, 2])``, which is the rotation about the
    world Y axis (the head's up axis in the NeRSemble export).
    The front-most camera (yaw closest to zero, which is image_idx 0 in
    the NeRSemble anchor convention) is always included.

    When the dataset has fewer than ``n_cameras`` cameras, every camera
    is returned (sorted by yaw) and ``n_cameras`` is effectively clamped
    to the dataset size. The NeRSemble training splits used by FaceGS
    have 8 cameras, so the canonical N=12 request collapses to N=8
    there.
    """
    c2w_all = cameras.camera_to_worlds
    if hasattr(c2w_all, "detach"):
        c2w_all = c2w_all.detach().cpu().numpy()
    c2w_all = np.asarray(c2w_all, dtype=np.float64)
    n_total = int(c2w_all.shape[0])
    yaws = np.arctan2(c2w_all[:, 0, 2], c2w_all[:, 2, 2])
    yaw_sorted = np.argsort(yaws)

    if n_total <= n_cameras:
        chosen = yaw_sorted.tolist()
        if 0 not in chosen:
            raise RuntimeError(
                "Front anchor image_idx 0 missing from dataset cameras."
            )
        return [int(i) for i in chosen]

    pick_in_sorted = np.linspace(0, n_total - 1, n_cameras).astype(int)
    chosen = list(yaw_sorted[pick_in_sorted].tolist())

    if 0 not in chosen:
        front_pos_in_sorted = int(np.where(yaw_sorted == 0)[0][0])
        closest_pick = int(np.argmin(np.abs(pick_in_sorted - front_pos_in_sorted)))
        chosen[closest_pick] = 0

    seen: List[int] = []
    for idx in chosen:
        if idx not in seen:
            seen.append(int(idx))
    while len(seen) < n_cameras:
        for idx in yaw_sorted.tolist():
            if int(idx) not in seen:
                seen.append(int(idx))
                break
    return seen[:n_cameras]


def _camera_to_world_matrix(camera: Any) -> np.ndarray:
    c2w = camera.camera_to_worlds
    if hasattr(c2w, "detach"):
        c2w = c2w.detach().cpu().numpy()
    c2w = np.asarray(c2w, dtype=np.float64)
    if c2w.ndim == 3 and c2w.shape[0] == 1:
        c2w = c2w[0]
    if c2w.shape == (3, 4):
        full = np.eye(4, dtype=np.float64)
        full[:3, :4] = c2w
        return full
    if c2w.shape == (4, 4):
        return c2w
    raise ValueError(f"Unexpected camera_to_worlds shape {c2w.shape}.")


def _render_rgb_uint8(pipeline: Any, camera: Any) -> np.ndarray:
    from src.ns.render_helpers import render_view  # noqa: PLC0415

    with torch.no_grad():
        rendered = render_view(pipeline, camera)
    rgb = np.asarray(rendered["rgb"])
    if rgb.dtype != np.uint8:
        if rgb.max() <= 1.0:
            rgb = (rgb * 255.0).clip(0, 255).astype(np.uint8)
        else:
            rgb = rgb.clip(0, 255).astype(np.uint8)
    return rgb


def _apply_sidecar_in_place(
    model: Any,
    sidecar: Dict[str, torch.Tensor],
    orig_features_dc: torch.Tensor,
    orig_features_rest: torch.Tensor | None,
) -> None:
    dc_param = model.gauss_params["features_dc"]
    new_fdc = sidecar["features_dc"].to(device=dc_param.device, dtype=dc_param.dtype)
    if new_fdc.shape != orig_features_dc.shape:
        raise ValueError(
            f"sidecar features_dc shape {tuple(new_fdc.shape)} != "
            f"ckpt {tuple(orig_features_dc.shape)}"
        )
    dc_param.data.copy_(new_fdc)
    if "features_rest" in sidecar:
        rest_param = model.gauss_params.get("features_rest")
        if rest_param is None:
            raise RuntimeError(
                "sidecar provides features_rest but model has no features_rest param"
            )
        new_rest = sidecar["features_rest"].to(device=rest_param.device, dtype=rest_param.dtype)
        if orig_features_rest is None or new_rest.shape != orig_features_rest.shape:
            raise ValueError(
                f"sidecar features_rest shape {tuple(new_rest.shape)} != "
                f"ckpt {tuple(orig_features_rest.shape) if orig_features_rest is not None else None}"
            )
        rest_param.data.copy_(new_rest)


def _restore_original(
    model: Any,
    orig_features_dc: torch.Tensor,
    orig_features_rest: torch.Tensor | None,
) -> None:
    model.gauss_params["features_dc"].data.copy_(orig_features_dc)
    if orig_features_rest is not None:
        rest_param = model.gauss_params.get("features_rest")
        if rest_param is not None:
            rest_param.data.copy_(orig_features_rest)


def _count_edited_gaussians(
    sidecar_fdc: torch.Tensor,
    orig_fdc: torch.Tensor,
    threshold: float = 1e-6,
) -> int:
    delta = sidecar_fdc.to(dtype=orig_fdc.dtype, device=orig_fdc.device) - orig_fdc
    flat = delta.reshape(delta.shape[0], -1)
    norms = torch.linalg.norm(flat, dim=1)
    return int((norms > float(threshold)).sum().item())


def _project_face_inclusive_mask(
    *,
    proxy: Any,
    canonical_face_inclusive: np.ndarray,
    camera: Any,
    view_shape: Tuple[int, int],
) -> np.ndarray:
    from src.editing.runtime.view_to_uv import project_canonical_mask_to_view  # noqa: PLC0415

    projected = project_canonical_mask_to_view(
        camera=camera,
        proxy=proxy,
        canonical_mask=canonical_face_inclusive.astype(np.float32),
        view_shape=view_shape,
    )
    return (projected > 0.5).astype(np.uint8) * 255


def main() -> int:
    from src.editing.runtime.region_masks import resolve_region_hard_mask  # noqa: PLC0415
    from src.face.canonical_bundle import load_canonical_bundle  # noqa: PLC0415
    from src.ns.load_pipeline import load_ns_pipeline  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--sidecar", required=True, type=Path)
    parser.add_argument("--canonical-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-cameras", type=int, default=12)
    args = parser.parse_args()

    for label, path in (
        ("--ckpt", args.ckpt),
        ("--config", args.config),
        ("--sidecar", args.sidecar),
        ("--canonical-dir", args.canonical_dir),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} path does not exist: {path}")

    args.out.mkdir(parents=True, exist_ok=True)

    print(f"loading pipeline from {args.config}")
    pipeline = load_ns_pipeline(str(args.config))
    model = getattr(pipeline, "model", pipeline)

    print(f"loading canonical bundle from {args.canonical_dir}")
    canonical = load_canonical_bundle(args.canonical_dir)
    proxy = canonical.get("surface_proxy")
    if proxy is None:
        raise RuntimeError(
            f"canonical bundle at {args.canonical_dir} has no surface_proxy"
        )
    face_inclusive = resolve_region_hard_mask(canonical, "face_inclusive")
    if not np.any(face_inclusive):
        raise RuntimeError("face_inclusive hard mask is empty in canonical bundle")

    print(f"loading sidecar from {args.sidecar}")
    sidecar = torch.load(str(args.sidecar), map_location="cpu", weights_only=False)
    if not isinstance(sidecar, dict) or "features_dc" not in sidecar:
        raise TypeError(
            f"sidecar {args.sidecar} is not a dict with features_dc; "
            f"got type={type(sidecar)}"
        )

    orig_fdc = model.gauss_params["features_dc"].data.clone()
    rest_param = model.gauss_params.get("features_rest")
    orig_rest = rest_param.data.clone() if rest_param is not None else None
    n_gaussians = int(orig_fdc.shape[0])

    n_edited = _count_edited_gaussians(sidecar["features_dc"], orig_fdc)
    print(
        f"n_gaussians={n_gaussians}, n_edited_gaussians={n_edited} "
        f"(||delta features_dc||_2 > 1e-6)"
    )

    train_cameras = pipeline.datamanager.train_dataset.cameras
    image_idxs = _select_eval_image_idxs(train_cameras, args.n_cameras)
    print(f"selected eval image_idxs (yaw-spread): {image_idxs}")

    yaws = np.arctan2(
        train_cameras.camera_to_worlds[..., 0, 2].detach().cpu().numpy(),
        train_cameras.camera_to_worlds[..., 2, 2].detach().cpu().numpy(),
    )
    eval_cameras_meta: List[Dict[str, Any]] = []
    for k, image_idx in enumerate(image_idxs):
        camera = train_cameras[image_idx : image_idx + 1]
        eval_cameras_meta.append(
            {
                "cam_index": k,
                "image_idx": int(image_idx),
                "yaw_deg": float(np.degrees(yaws[image_idx])),
                "c2w": _camera_to_world_matrix(camera).tolist(),
            }
        )

    render_start = time.time()

    print("rendering before frames + projected masks")
    for k, image_idx in enumerate(image_idxs):
        camera = train_cameras[image_idx : image_idx + 1]
        rgb_before = _render_rgb_uint8(pipeline, camera)
        view_shape = (int(rgb_before.shape[0]), int(rgb_before.shape[1]))
        mask = _project_face_inclusive_mask(
            proxy=proxy,
            canonical_face_inclusive=face_inclusive,
            camera=camera,
            view_shape=view_shape,
        )
        Image.fromarray(rgb_before).save(args.out / f"cam_{k:02d}_before.png")
        Image.fromarray(mask).save(args.out / f"cam_{k:02d}_mask.png")
        print(
            f"  cam_{k:02d}: image_idx={image_idx} "
            f"view={view_shape[1]}x{view_shape[0]} "
            f"mask_nz_frac={float((mask > 0).mean()):.4f}"
        )

    print("applying sidecar and rendering after frames")
    _apply_sidecar_in_place(model, sidecar, orig_fdc, orig_rest)
    try:
        for k, image_idx in enumerate(image_idxs):
            camera = train_cameras[image_idx : image_idx + 1]
            rgb_after = _render_rgb_uint8(pipeline, camera)
            Image.fromarray(rgb_after).save(args.out / f"cam_{k:02d}_after.png")
    finally:
        _restore_original(model, orig_fdc, orig_rest)

    render_seconds = float(time.time() - render_start)

    (args.out / "eval_cameras.json").write_text(
        json.dumps(eval_cameras_meta, indent=2),
        encoding="utf-8",
    )
    summary = {
        "n_gaussians": n_gaussians,
        "n_edited_gaussians": n_edited,
        "n_cameras_requested": int(args.n_cameras),
        "n_cameras": len(image_idxs),
        "image_idxs": [int(i) for i in image_idxs],
        "render_seconds": render_seconds,
        "ckpt": str(args.ckpt),
        "config": str(args.config),
        "sidecar": str(args.sidecar),
        "canonical_dir": str(args.canonical_dir),
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"DONE. {len(image_idxs)} cameras in {render_seconds:.1f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
