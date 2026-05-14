"""Export a Nerfstudio splatfacto checkpoint to the INRIA 3DGS .ply format.

The output PLY follows the layout that every web Gaussian-Splatting viewer
expects (Mark Kellogg three.js viewer, SuperSplat, PlayCanvas, etc.):

    x y z nx ny nz
    f_dc_0 f_dc_1 f_dc_2
    f_rest_0 .. f_rest_44     (SH bands 1-3, channel-major: R 0-14, G 15-29, B 30-44)
    opacity                    (pre-sigmoid logit; viewer applies sigmoid)
    scale_0 scale_1 scale_2    (pre-exp log scales; viewer applies exp)
    rot_0 rot_1 rot_2 rot_3    (quaternion w, x, y, z; will be normalized)

Splatfacto stores the same parameter conventions (logits / log-scales /
unnormalized quats), so this exporter is just a tensor reshape + binary
PLY write. No retraining, no surgery.

Usage:
    python scripts/export_splat_to_inria_ply.py \\
        --ckpt outputs/.../nerfstudio_models/step-000029999.ckpt \\
        --out  outputs/.../viewer/splat.ply

Optional flags:
    --apply-edit-sidecar PATH   Apply an edited_appearance.pt sidecar before
                                writing the PLY so the exported splat reflects
                                a pipeline edit (e.g. clown writeback).
    --opacity-min 0.005         Drop Gaussians with sigmoid(opacity) below this
                                to slim the file (default: keep all).
    --scale-multiplier 1.5      Multiply each Gaussian's exp(scales) by this
                                factor (adds log(k) to the stored log-scales).
                                Use to make splats visually thicker.
    --scale-only-edited         Only inflate Gaussians whose features_dc was
                                changed by the sidecar. Requires
                                --apply-edit-sidecar. Without this flag,
                                --scale-multiplier inflates every Gaussian.
    --scale-mask-threshold 1e-6 Per-Gaussian L2 threshold on the features_dc
                                delta used to decide which Gaussians count
                                as "edited" for --scale-only-edited.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import torch


_HEADER_NAMES = (
    ["x", "y", "z", "nx", "ny", "nz"]
    + ["f_dc_0", "f_dc_1", "f_dc_2"]
    + [f"f_rest_{i}" for i in range(45)]
    + ["opacity"]
    + ["scale_0", "scale_1", "scale_2"]
    + ["rot_0", "rot_1", "rot_2", "rot_3"]
)


def _extract_gauss_params(ckpt_path: Path) -> Dict[str, np.ndarray]:
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = blob.get("pipeline", blob.get("model", blob))
    needed = ("means", "features_dc", "features_rest", "opacities", "scales", "quats")
    out: Dict[str, np.ndarray] = {}
    for name in needed:
        candidates = [k for k in sd.keys() if k.endswith(f"gauss_params.{name}")]
        if not candidates:
            raise KeyError(f"checkpoint missing gauss_params.{name}; keys sample={list(sd.keys())[:8]}")
        out[name] = sd[candidates[0]].detach().cpu().float().numpy()
    return out


def _maybe_apply_sidecar(params: Dict[str, np.ndarray], sidecar_path: Path) -> np.ndarray:
    """Apply an ``edited_appearance.pt`` sidecar onto ``params``.

    The sidecar produced by ``persist_appearance_edits`` stores absolute
    post-edit ``features_dc`` (and optionally ``features_rest``). Older
    sidecars stored the delta under ``features_dc_delta`` /
    ``delta_features_dc``. Both shapes are accepted.

    Returns a per-Gaussian L2 norm of the applied features_dc delta, which
    callers use to identify which Gaussians the edit actually touched.
    """
    blob = torch.load(str(sidecar_path), map_location="cpu", weights_only=False)
    if not isinstance(blob, dict):
        raise TypeError(f"sidecar {sidecar_path} is not a dict; got {type(blob)}")

    original_fdc = params["features_dc"].copy()
    fdc_delta_arr = blob.get("features_dc_delta") or blob.get("delta_features_dc")
    if fdc_delta_arr is not None:
        fdc_delta_arr = np.asarray(fdc_delta_arr, dtype=np.float32)
        if fdc_delta_arr.shape != original_fdc.shape:
            raise ValueError(
                f"sidecar features_dc_delta shape {fdc_delta_arr.shape} != "
                f"ckpt {original_fdc.shape}"
            )
        params["features_dc"] = original_fdc + fdc_delta_arr
    elif "features_dc" in blob:
        new_fdc = np.asarray(blob["features_dc"], dtype=np.float32)
        if new_fdc.shape != original_fdc.shape:
            raise ValueError(
                f"sidecar features_dc shape {new_fdc.shape} != ckpt {original_fdc.shape}"
            )
        params["features_dc"] = new_fdc
        if "features_rest" in blob:
            new_rest = np.asarray(blob["features_rest"], dtype=np.float32)
            if new_rest.shape != params["features_rest"].shape:
                raise ValueError(
                    f"sidecar features_rest shape {new_rest.shape} != "
                    f"ckpt {params['features_rest'].shape}"
                )
            params["features_rest"] = new_rest
    else:
        raise KeyError(
            f"sidecar {sidecar_path} has neither features_dc nor "
            f"features_dc_delta; keys={list(blob.keys())}"
        )

    delta = params["features_dc"] - original_fdc
    return np.linalg.norm(delta.reshape(delta.shape[0], -1), axis=1)


def _inflate_scales(
    params: Dict[str, np.ndarray],
    multiplier: float,
    selection_mask: np.ndarray | None,
) -> int:
    """Add ``log(multiplier)`` to ``params['scales']`` for the selected rows.

    ``params['scales']`` are stored as log-scales in Splatfacto/INRIA
    layout, so additive shifts in log-space correspond to multiplicative
    scaling of the rendered ellipsoid axes. Returns the number of
    Gaussians whose scale was modified.
    """
    if multiplier == 1.0:
        return 0
    if multiplier <= 0.0:
        raise ValueError(f"--scale-multiplier must be > 0, got {multiplier}")
    log_shift = float(np.log(multiplier))
    scales = params["scales"]
    if selection_mask is None:
        params["scales"] = scales + log_shift
        return scales.shape[0]
    if selection_mask.shape[0] != scales.shape[0]:
        raise ValueError(
            f"selection_mask length {selection_mask.shape[0]} != scales rows {scales.shape[0]}"
        )
    scales = scales.copy()
    scales[selection_mask] += log_shift
    params["scales"] = scales
    return int(selection_mask.sum())


def _build_payload(params: Dict[str, np.ndarray], opacity_min: float | None) -> np.ndarray:
    means = np.asarray(params["means"], dtype=np.float32)
    n = means.shape[0]
    f_dc = np.asarray(params["features_dc"], dtype=np.float32).reshape(n, 3)
    f_rest = np.asarray(params["features_rest"], dtype=np.float32)
    if f_rest.shape != (n, 15, 3):
        raise ValueError(
            f"features_rest expected shape ({n}, 15, 3); got {f_rest.shape}"
        )
    f_rest = np.transpose(f_rest, (0, 2, 1)).reshape(n, 45)

    opacities = np.asarray(params["opacities"], dtype=np.float32).reshape(n, 1)
    scales = np.asarray(params["scales"], dtype=np.float32).reshape(n, 3)
    quats = np.asarray(params["quats"], dtype=np.float32).reshape(n, 4)
    quats = quats / np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)

    keep = np.ones(n, dtype=bool)
    if opacity_min is not None:
        sig = 1.0 / (1.0 + np.exp(-opacities[:, 0]))
        keep = sig >= float(opacity_min)
    n_keep = int(keep.sum())
    means = means[keep]
    f_dc = f_dc[keep]
    f_rest = f_rest[keep]
    opacities = opacities[keep]
    scales = scales[keep]
    quats = quats[keep]
    normals = np.zeros((n_keep, 3), dtype=np.float32)

    payload = np.concatenate(
        [means, normals, f_dc, f_rest, opacities, scales, quats],
        axis=1,
    ).astype(np.float32, copy=False)
    expected_cols = 3 + 3 + 3 + 45 + 1 + 3 + 4
    if payload.shape[1] != expected_cols:
        raise RuntimeError(
            f"payload column count {payload.shape[1]} != {expected_cols}"
        )
    return payload


def _write_ply(out_path: Path, payload: np.ndarray) -> None:
    n = payload.shape[0]
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
    ] + [f"property float {name}" for name in _HEADER_NAMES] + ["end_header", ""]
    header = ("\n".join(header_lines)).encode("ascii")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(payload.astype("<f4").tobytes(order="C"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--apply-edit-sidecar", type=Path, default=None)
    parser.add_argument("--opacity-min", type=float, default=None)
    parser.add_argument(
        "--scale-multiplier",
        type=float,
        default=1.0,
        help="Multiply exp(scales) by this factor (default 1.0 = unchanged).",
    )
    parser.add_argument(
        "--scale-only-edited",
        action="store_true",
        help="Restrict --scale-multiplier to Gaussians whose features_dc was "
             "modified by --apply-edit-sidecar.",
    )
    parser.add_argument(
        "--scale-mask-threshold",
        type=float,
        default=1e-6,
        help="L2 threshold on per-Gaussian features_dc delta for "
             "--scale-only-edited (default 1e-6).",
    )
    args = parser.parse_args()

    if not args.ckpt.is_file():
        raise FileNotFoundError(args.ckpt)
    if args.scale_only_edited and args.apply_edit_sidecar is None:
        raise ValueError("--scale-only-edited requires --apply-edit-sidecar")

    params = _extract_gauss_params(args.ckpt)
    print(f"loaded checkpoint with {params['means'].shape[0]} gaussians")

    edit_norms: np.ndarray | None = None
    if args.apply_edit_sidecar is not None:
        edit_norms = _maybe_apply_sidecar(params, args.apply_edit_sidecar)
        n_edited = int((edit_norms > args.scale_mask_threshold).sum())
        print(
            f"applied edit sidecar: {args.apply_edit_sidecar} "
            f"(edited {n_edited} / {edit_norms.shape[0]} gaussians, "
            f"mean delta L2={float(edit_norms.mean()):.4f})"
        )

    if args.scale_multiplier != 1.0:
        if args.scale_only_edited:
            assert edit_norms is not None
            mask = edit_norms > args.scale_mask_threshold
        else:
            mask = None
        n_inflated = _inflate_scales(params, args.scale_multiplier, mask)
        scope = "edited" if args.scale_only_edited else "all"
        print(
            f"inflated scales by x{args.scale_multiplier:.3f} "
            f"on {n_inflated} ({scope}) gaussians"
        )

    payload = _build_payload(params, args.opacity_min)
    print(f"writing {payload.shape[0]} gaussians to {args.out}")
    _write_ply(args.out, payload)
    print(f"DONE. Size: {args.out.stat().st_size / (1024 ** 2):.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
