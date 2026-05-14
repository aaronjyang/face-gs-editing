"""Single-owner sequential UV deposition pipeline.

The pipeline is intentionally short:

  1. Load the hand-written ``EditSpec`` JSON.
  2. Load the canonical FLAME/VHAP bundle (mesh, UV layout, hard region
     masks, per-Gaussian records).
  3. Validate the spec against the bundle (region exists; hard mask
     non-empty).
  4. Snapshot the live appearance so we can render a clean before-image.
  5. Dispatch the editor backend (paint validators, IP2P baseline, or
     SDXL anchor-view diffusion). The backend is responsible for
     producing a canonical UV delta and the owner mask. No averaging
     happens anywhere in the stack.
  6. Sample the resulting ``base_canvas + uv_delta`` per Gaussian via
     ``record.canonical_uv``, gated by:
       * the canonical hard region mask (Phase E gate),
       * a small region_membership floor for structural correctness.
  7. Write per-Gaussian RGB into ``features_dc`` and damp higher-order SH
     only on Gaussians with meaningful edited UV coverage, preserving the
     original high-frequency appearance elsewhere.
  8. Render before/after PNGs through the anchor cameras for diagnostics.
  9. Persist the edited appearance bundle and write ``stats.json``.

There is no LLM, no view fusion, no preserve mask, no soft masks, no
trusted-delta refinement, no writeback profile. Anything new gets
re-introduced surgically when a specific failure mode shows up - never
preemptively.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from src.editing.backends.editor_backends import dispatch_editor
from src.editing.backends.model_paths import scratch_root
from src.editing.edit_spec import EditSpec, load_edit_spec, validate_against_bundle
from src.editing.gaussian_writeback import (
    compose_edited_canvas,
    sample_uv_delta_into_records,
)
from src.editing.runtime.anchor_view_selector import (
    select_anchor_views,
    select_anchor_views_by_editor_disagreement,
    select_anchor_views_for_region,
)
from src.editing.runtime.intent_dispatcher import (
    explain_intent_overrides,
    tune_spec_for_intent,
)
from src.editing.runtime.mask_stack import resolve_canonical_mask
from src.face.canonical_bundle import load_canonical_bundle
from src.face.edit_runner_utils import render_rgb_uint8
from src.io.image_utils import save_image, save_rgb_image
from src.io.json_utils import write_json
from src.ns.appearance_edit import (
    apply_appearance_edits,
    persist_appearance_edits,
    restore_appearance,
    snapshot_appearance,
)
from src.ns.camera_utils import get_dataset_cameras
from src.ns.load_pipeline import load_ns_pipeline


def _save_owner_mask_png(owner_mask: Optional[np.ndarray], path: Path) -> None:
    if owner_mask is None:
        return
    vis = np.zeros(owner_mask.shape + (3,), dtype=np.uint8)
    vis[owner_mask == 0] = (180, 60, 60)
    vis[owner_mask == 1] = (60, 180, 60)
    vis[owner_mask == 2] = (60, 60, 180)
    vis[owner_mask >= 3] = (200, 200, 60)
    vis[owner_mask < 0] = (32, 32, 32)
    save_rgb_image(vis, path)


def _save_uv_delta_png(uv_delta_rgb: np.ndarray, path: Path) -> None:
    magnitude = np.clip(np.mean(np.abs(uv_delta_rgb), axis=-1), 0.0, 255.0).astype(np.uint8)
    save_image(magnitude, path)


def _save_makeup_atlas(atlas: Optional[Dict[str, Any]], outdir: Path) -> Dict[str, Any]:
    if not atlas:
        return {"saved": False}
    atlas_dir = outdir / "makeup_atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)
    base = np.clip(atlas["base_color_delta"].astype(np.float32) + 128.0, 0, 255).astype(np.uint8)
    detail = np.clip(atlas["detail_residual"].astype(np.float32) + 128.0, 0, 255).astype(np.uint8)
    alpha = np.clip(atlas["alpha_confidence"].astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
    save_rgb_image(base, atlas_dir / "base_color_delta_centered.png")
    save_rgb_image(detail, atlas_dir / "detail_residual_centered.png")
    save_image(alpha, atlas_dir / "alpha_confidence.png")
    owner = np.asarray(atlas.get("owner_view"))
    if owner.size:
        _save_owner_mask_png(owner, atlas_dir / "owner_view.png")
    meta = dict(atlas.get("meta") or {})
    meta["saved"] = True
    meta["path"] = str(atlas_dir)
    write_json(atlas_dir / "meta.json", meta)
    return meta


def _rough_full_face_coverage_report(
    *,
    final_mask: np.ndarray,
    target_mask: np.ndarray,
    region_name: str,
    uv_delta_rgb: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Coarse UV coverage check for full-face makeup acceptance runs."""
    if str(region_name).strip().lower() not in {"face", "full_face", "skin", "face_inclusive"}:
        return {"enabled": False}
    base = np.asarray(final_mask).astype(bool)
    target = np.asarray(target_mask).astype(bool)
    edit_signal: Optional[np.ndarray] = None
    if uv_delta_rgb is not None:
        edit_signal = (
            np.mean(np.abs(np.asarray(uv_delta_rgb, dtype=np.float32)), axis=-1)
            >= float(os.environ.get("FACEGS_FULL_FACE_EDIT_SIGNAL_DELTA", "8.0"))
        )
    if not np.any(base):
        return {"enabled": True, "valid": False, "reason": "empty_final_mask"}

    ys, xs = np.nonzero(base)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h = max(1, y1 - y0)
    w = max(1, x1 - x0)
    boxes = {
        "total_face": (x0, y0, x1, y1),
        "forehead": (x0 + w // 5, y0, x1 - w // 5, y0 + h // 3),
        "nose": (x0 + 2 * w // 5, y0 + h // 3, x1 - 2 * w // 5, y0 + 2 * h // 3),
        "left_cheek": (x0, y0 + h // 3, x0 + 2 * w // 5, y0 + 2 * h // 3),
        "right_cheek": (x1 - 2 * w // 5, y0 + h // 3, x1, y0 + 2 * h // 3),
        "chin": (x0 + w // 4, y1 - h // 3, x1 - w // 4, y1),
    }
    regions: Dict[str, Dict[str, Any]] = {}
    valid = True
    for name, (xa, ya, xb, yb) in boxes.items():
        roi = np.zeros_like(base, dtype=bool)
        roi[max(0, ya):max(0, yb), max(0, xa):max(0, xb)] = True
        denom_mask = base & roi
        denom = int(denom_mask.sum())
        hit = int((target & denom_mask).sum())
        frac = float(hit) / max(1.0, float(denom))
        threshold = 0.95 if name == "total_face" else 0.90
        edit_hit = None
        edit_frac = None
        edit_threshold = 0.90 if name == "total_face" else 0.85
        if edit_signal is not None:
            edit_hit = int((target & edit_signal & denom_mask).sum())
            edit_frac = float(edit_hit) / max(1.0, float(denom))
        part_valid = denom > 0 and frac >= threshold
        if edit_frac is not None:
            part_valid = part_valid and edit_frac >= edit_threshold
        valid = valid and part_valid
        entry = {
            "base_pixels": denom,
            "covered_pixels": hit,
            "fraction": frac,
            "threshold": threshold,
            "valid": bool(part_valid),
        }
        if edit_hit is not None and edit_frac is not None:
            entry.update(
                {
                    "edit_signal_pixels": edit_hit,
                    "edit_signal_fraction": edit_frac,
                    "edit_signal_threshold": edit_threshold,
                }
            )
        regions[name] = entry
    return {"enabled": True, "valid": bool(valid), "regions": regions}


def _writeback_region_record_coverage(
    *,
    records: List[Any],
    edited_ids: List[int],
    region_name: str,
) -> Dict[str, Any]:
    """Report whether the refiner/writeback edit set covers key face parts."""

    if str(region_name).strip().lower() not in {
        "face",
        "full_face",
        "skin",
        "face_inclusive",
    }:
        return {"enabled": False}
    edited = {int(v) for v in edited_ids}
    regions: Dict[str, Any] = {}
    valid = True
    thresholds = {
        "nose": 0.95,
        "lips": 0.95,
        "brows": 0.9,
        "face": 0.9,
    }
    for name, threshold in thresholds.items():
        members = [
            r
            for r in records
            if getattr(r, "canonical_visible", False)
            and float((getattr(r, "region_membership", {}) or {}).get(name, 0.0)) > 0.0
        ]
        denom = len(members)
        hit = sum(1 for r in members if int(r.gaussian_id) in edited)
        fraction = float(hit / max(1, denom))
        ok = bool(denom == 0 or fraction >= threshold)
        valid = valid and ok
        regions[name] = {
            "member_records": int(denom),
            "edited_records": int(hit),
            "fraction": fraction,
            "threshold": float(threshold),
            "valid": ok,
        }
    return {"enabled": True, "valid": bool(valid), "regions": regions}


def _protected_refiner_gaussian_ids(
    *,
    records: List[Any],
    region_name: str,
) -> List[int]:
    """Keep semantic accent regions from being pruned during refinement."""

    if str(region_name).strip().lower() not in {
        "face",
        "full_face",
        "skin",
        "face_inclusive",
    }:
        return []
    protected_regions = ("nose", "lips")
    ids = []
    for record in records:
        membership = getattr(record, "region_membership", {}) or {}
        if any(float(membership.get(name, 0.0)) > 0.0 for name in protected_regions):
            ids.append(int(record.gaussian_id))
    return sorted(set(ids))


def _render_anchor_views_to_dir(
    pipeline: Any,
    anchors: List[Any],
    outdir: Path,
    suffix: str,
) -> Dict[str, str]:
    outdir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}
    for anchor in anchors:
        rgb = render_rgb_uint8(pipeline, anchor.camera)
        name = f"anchor_{int(anchor.image_idx):04d}_{suffix}.png"
        save_rgb_image(rgb, outdir / name)
        paths[str(int(anchor.image_idx))] = str(outdir / name)
    return paths


def _per_view_l1(before_paths: Dict[str, str], after_paths: Dict[str, str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key, b_path in before_paths.items():
        a_path = after_paths.get(key)
        if a_path is None:
            continue
        before = np.asarray(Image.open(b_path).convert("RGB"), dtype=np.float32)
        after = np.asarray(Image.open(a_path).convert("RGB"), dtype=np.float32)
        if before.shape != after.shape:
            continue
        out[key] = float(np.mean(np.abs(after - before)) / 255.0)
    return out


def _choose_higher_sh_scale(spec: EditSpec) -> float:
    region = str(spec.region_name).strip().lower()
    prompt = str(spec.prompt).lower()
    if region in {"face", "full_face", "skin", "face_inclusive"} and any(
        phrase in prompt
        for phrase in ("clown", "white face paint", "clown makeup", "painted face")
    ):
        if bool(getattr(spec, "refiner_enabled", False)):
            return float(
                os.environ.get(
                    "FACEGS_FULL_FACE_HIGHER_SH_SCALE_REFINER",
                    "0.0",
                )
            )
        return float(os.environ.get("FACEGS_FULL_FACE_HIGHER_SH_SCALE", "0.12"))
    return float(os.environ.get("FACEGS_DEFAULT_HIGHER_SH_SCALE", "0.35"))


def _select_anchors_for_run(spec: EditSpec, canonical: Dict[str, Any], pipeline: Any):
    """Mirror the runner's anchor selection so before/after PNGs are rendered
    through the same cameras the backend used."""
    camera_entries = get_dataset_cameras(pipeline)
    if spec.anchor_image_ids:
        return select_anchor_views(
            canonical=canonical,
            camera_entries=camera_entries,
            n_anchors=len(spec.anchor_image_ids),
            explicit_image_ids=list(spec.anchor_image_ids),
        )
    if spec.anchor_score_mode == "lpips_disagreement":
        rendered_provider = lambda cam: render_rgb_uint8(pipeline, cam)  # noqa: E731

        def editor_provider(rgb_uint8: np.ndarray) -> np.ndarray:
            return _refiner_dispatch_diffusion(spec=spec, image_rgb=rgb_uint8)

        return select_anchor_views_by_editor_disagreement(
            canonical=canonical,
            camera_entries=camera_entries,
            pipeline=pipeline,
            n_anchors=int(spec.n_anchors),
            region_name=spec.region_name,
            rendered_provider=rendered_provider,
            editor_provider=editor_provider,
        )
    return select_anchor_views_for_region(
        canonical=canonical,
        camera_entries=camera_entries,
        pipeline=pipeline,
        n_anchors=int(spec.n_anchors),
        region_name=spec.region_name,
    )


def run_edit_spec(
    *,
    config_path: str,
    canonical_dir: Path,
    spec_path: Path,
    outdir: Path,
    persist_edits: bool = True,
    pipeline_override: Optional[Any] = None,
    region_membership_floor: float = 0.05,
    enable_refiner_override: Optional[bool] = None,
    refiner_steps_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Run a single hand-written EditSpec through the staged pipeline.

    Stages:
      1. Resolve final canonical mask (Phase 0 multi-source stack).
      2. Select anchors (target-aware, Phase 2B).
      3. Dispatch the editor backend (Phase 1, single-owner deposition).
      4. Sample UV delta into per-Gaussian RGB; apply to features_dc.
      5. Optionally run the iterative refiner (Phase 3).
      6. Render before/after PNGs and persist diagnostics.
    """
    t0 = time.time()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("[1/8] Loading EditSpec ...")
    spec = load_edit_spec(spec_path)
    if enable_refiner_override is not None:
        # Construct a new spec with the overridden refiner_enabled (and
        # optionally refiner_steps). EditSpec is frozen, so we go via dict.
        payload = spec.to_dict()
        payload["refiner_enabled"] = bool(enable_refiner_override)
        if refiner_steps_override is not None:
            payload["refiner_steps"] = int(refiner_steps_override)
        spec = EditSpec.from_dict(payload)
    intent_explain = explain_intent_overrides(spec)
    spec_tuned = tune_spec_for_intent(spec)
    if spec_tuned is not spec:
        applied = {
            k: v for k, v in spec_tuned.to_dict().items() if v != spec.to_dict().get(k)
        }
        if applied:
            print(
                f"    intent dispatcher ({spec.edit_intent!r}) applied overrides: {applied}"
            )
        spec = spec_tuned
    spec.save(outdir / "edit_spec.json")
    print(
        f"    region={spec.region_name!r} mode={spec.editor_mode!r} "
        f"n_anchors={spec.n_anchors} seed={spec.seed} "
        f"refiner={'on' if spec.refiner_enabled else 'off'} "
        f"intent={spec.edit_intent!r}"
    )

    print("[2/8] Loading canonical bundle ...")
    canonical = load_canonical_bundle(Path(canonical_dir))
    validate_against_bundle(spec, canonical)

    print("[3/8] Loading Nerfstudio pipeline ...")
    pipeline = pipeline_override or load_ns_pipeline(config_path)

    print("[4/8] Resolving multi-source canonical mask ...")
    final_mask, mask_diag = resolve_canonical_mask(
        spec=spec, canonical=canonical, anchor_rgb=None, anchor_camera=None,
    )
    save_image(final_mask.astype(np.uint8) * 255, outdir / "final_canonical_mask.png")

    anchors = _select_anchors_for_run(spec, canonical, pipeline)
    print(
        "    anchors: "
        + ", ".join(
            f"#{a.image_idx} ({a.angular_offset_deg:.1f} deg)" for a in anchors
        )
    )

    snapshot = snapshot_appearance(pipeline)

    before_paths = _render_anchor_views_to_dir(
        pipeline, anchors, outdir / "renders", suffix="before"
    )

    # Pre-edit pre-render of all training cameras for the GE-style refiner
    # cache. We capture this BEFORE deposition so the cache never needs to
    # restore appearance during refinement (which would invalidate the
    # in-flight optimiser state).
    prerendered_frames: Dict[int, np.ndarray] = {}
    if spec.refiner_enabled and spec.refiner_steps > 0:
        camera_entries_full = get_dataset_cameras(pipeline)
        cap = max(int(spec.refiner_n_views), 1)
        if cap < len(camera_entries_full):
            idxs = np.linspace(0, len(camera_entries_full) - 1, num=cap).astype(int).tolist()
            cache_cameras = [camera_entries_full[i] for i in idxs]
        else:
            cache_cameras = list(camera_entries_full)
        print(
            f"[5b/8] Pre-rendering {len(cache_cameras)} training cameras "
            "for refiner origin-frame cache ..."
        )
        for entry in cache_cameras:
            rgb = render_rgb_uint8(pipeline, entry["camera"])
            prerendered_frames[int(entry["image_idx"])] = rgb

    print(f"[5/8] Dispatching backend {spec.editor_mode!r} ...")
    backend_fn = dispatch_editor(spec.editor_mode)
    result = backend_fn(spec, canonical, pipeline)

    edited_canvas = compose_edited_canvas(
        base_canvas=canonical["canvas_rgb"],
        uv_delta_rgb=result.uv_delta_rgb,
        canonical_target_mask=result.canonical_target_mask,
        uv_target_rgb=getattr(result, "uv_target_rgb", None),
    )
    save_rgb_image(edited_canvas, outdir / "edited_canvas.png")
    _save_uv_delta_png(result.uv_delta_rgb, outdir / "uv_delta.png")
    _save_owner_mask_png(result.owner_mask, outdir / "owner_mask.png")
    atlas_meta = _save_makeup_atlas(result.makeup_atlas, outdir)
    save_image(
        (result.canonical_target_mask.astype(np.uint8) * 255),
        outdir / "canonical_target_mask.png",
    )
    full_face_coverage = _rough_full_face_coverage_report(
        final_mask=final_mask,
        target_mask=result.canonical_target_mask,
        region_name=spec.region_name,
        uv_delta_rgb=result.uv_delta_rgb,
    )

    print("[6/8] Sampling UV delta into Gaussian records ...")
    edited_ids, edited_rgb, sampling_stats = sample_uv_delta_into_records(
        records=canonical["records"],
        base_canvas=canonical["canvas_rgb"],
        uv_delta_rgb=result.uv_delta_rgb,
        canonical_target_mask=result.canonical_target_mask,
        uv_target_rgb=getattr(result, "uv_target_rgb", None),
        region_name=spec.region_name,
        region_membership_floor=region_membership_floor,
    )
    print(
        f"    edited {sampling_stats['num_edited']} / {sampling_stats['num_records']} "
        f"Gaussians (skipped: outside={sampling_stats['skipped_outside_mask']}, "
        f"membership={sampling_stats['skipped_membership_below_floor']})"
    )
    writeback_region_coverage = _writeback_region_record_coverage(
        records=canonical["records"],
        edited_ids=edited_ids,
        region_name=spec.region_name,
    )
    if bool(writeback_region_coverage.get("enabled")) and not bool(
        writeback_region_coverage.get("valid")
    ):
        print(
            "[warn] writeback region coverage below threshold: "
            f"{writeback_region_coverage}",
            flush=True,
        )

    higher_sh_scale = _choose_higher_sh_scale(spec)
    print(
        f"[7/8] Writing per-Gaussian RGB into features_dc "
        f"(higher_sh_scale={higher_sh_scale:.2f}) ..."
    )
    writeback_meta = apply_appearance_edits(
        pipeline,
        edited_ids,
        edited_rgb,
        zero_higher_sh=False,
        higher_sh_scale=higher_sh_scale,
    )

    refiner_meta: Optional[Dict[str, Any]] = None
    if spec.refiner_enabled:
        print(f"[7b/8] Running iterative refiner ({spec.refiner_steps} steps) ...")
        protected_refiner_ids = _protected_refiner_gaussian_ids(
            records=canonical["records"],
            region_name=spec.region_name,
        )
        refiner_meta = _run_refiner_stage(
            spec=spec,
            pipeline=pipeline,
            canonical=canonical,
            anchors=anchors,
            edited_gaussian_ids=edited_ids,
            protected_gaussian_ids=protected_refiner_ids,
            final_mask=final_mask,
            canonical_target_mask=result.canonical_target_mask,
            edited_canvas=edited_canvas,
            prerendered_frames=prerendered_frames,
        )
    else:
        print("[7b/8] refiner disabled in spec; skipping.")

    after_paths = _render_anchor_views_to_dir(
        pipeline, anchors, outdir / "renders", suffix="after"
    )
    per_view_l1 = _per_view_l1(before_paths, after_paths)

    persist_meta: Optional[Dict[str, Any]] = None
    if persist_edits:
        persist_meta = persist_appearance_edits(
            pipeline,
            outdir / "edited_appearance.pt",
            metadata={
                "edit_spec": spec.to_dict(),
                "num_edited_gaussians": int(writeback_meta["num_edited"]),
            },
        )
    restore_meta: Dict[str, Any] = {"attempted": True, "restored": True}
    try:
        restore_appearance(pipeline, snapshot)
    except Exception as exc:  # noqa: BLE001
        # Region densification/pruning legitimately changes Gaussian row
        # counts. The edited bundle has already been persisted; failing the
        # whole run during best-effort cleanup would throw away diagnostics.
        restore_meta = {
            "attempted": True,
            "restored": False,
            "reason": str(exc),
        }
        print(f"[cleanup] restore_appearance skipped: {exc}", flush=True)

    print("[8/8] Writing stats.json ...")
    stats: Dict[str, Any] = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "edit_spec": spec.to_dict(),
        "intent_dispatcher": intent_explain,
        "mask_stack": mask_diag,
        "anchors": [
            {
                "image_idx": int(a.image_idx),
                "source_name": a.source_name,
                "angular_offset_deg": float(a.angular_offset_deg),
            }
            for a in anchors
        ],
        "sampling_stats": sampling_stats,
        "writeback_region_coverage": writeback_region_coverage,
        "writeback_meta": writeback_meta,
        "backend_diagnostics": result.diagnostics,
        "makeup_atlas": atlas_meta,
        "full_face_coverage": full_face_coverage,
        "render_per_view_l1": per_view_l1,
        "render_mean_l1": (
            float(np.mean(list(per_view_l1.values()))) if per_view_l1 else 0.0
        ),
        "persist_meta": persist_meta,
        "restore_meta": restore_meta,
        "refiner_meta": refiner_meta,
        "outputs": {
            "edited_canvas": str(outdir / "edited_canvas.png"),
            "uv_delta": str(outdir / "uv_delta.png"),
            "owner_mask": str(outdir / "owner_mask.png"),
            "canonical_target_mask": str(outdir / "canonical_target_mask.png"),
            "final_canonical_mask": str(outdir / "final_canonical_mask.png"),
            "renders_before": before_paths,
            "renders_after": after_paths,
        },
    }
    write_json(outdir / "stats.json", stats)
    return stats


def _run_refiner_stage(
    *,
    spec: EditSpec,
    pipeline: Any,
    canonical: Dict[str, Any],
    anchors: List[Any],
    edited_gaussian_ids: List[int],
    protected_gaussian_ids: List[int],
    final_mask: np.ndarray,
    canonical_target_mask: np.ndarray,
    edited_canvas: np.ndarray,
    prerendered_frames: Dict[int, np.ndarray],
) -> Dict[str, Any]:
    """Wire the iterative refiner into the runtime.

    Build the refiner's hooks against the live pipeline and the
    pre-rendered training-camera frames captured before deposition.
    The refiner samples views from the full training-camera list (not
    just anchors) to match GaussianEditor's loop; we cap the cache via
    ``spec.refiner_n_views`` for memory.
    """
    from src.editing.refine.iterative_refiner import (  # noqa: PLC0415
        IterativeRefiner,
        RefinerHooks,
    )
    from src.editing.runtime.view_to_uv import (  # noqa: PLC0415
        project_canonical_mask_to_view,
        project_view_delta_to_uv,
    )
    from src.face.mesh_proxy import project_texture_to_view  # noqa: PLC0415
    from src.ns.render_helpers import render_view_tensor  # noqa: PLC0415

    proxy = canonical.get("surface_proxy")
    if proxy is None:
        return {"skipped": True, "reason": "no surface_proxy on bundle"}

    if "flux_kontext" in str(spec.editor_mode):
        try:
            from src.editing.backends.anchor_view_flux_kontext import (  # noqa: PLC0415
                clear_flux_kontext_cache,
            )

            clear_flux_kontext_cache()
            print("[refiner] released cached FLUX pipeline before optimization", flush=True)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"failed to release FLUX cache before refiner: {exc}") from exc

    camera_entries_full = get_dataset_cameras(pipeline)
    by_idx = {int(e["image_idx"]): e for e in camera_entries_full}
    cache_cameras: List[Dict[str, Any]] = []
    for image_idx in prerendered_frames:
        entry = by_idx.get(int(image_idx))
        if entry is not None:
            cache_cameras.append(entry)

    def camera_provider(image_idx: int):
        entry = by_idx.get(int(image_idx))
        if entry is None:
            raise KeyError(
                f"refiner camera_provider: image_idx={image_idx} not in dataset"
            )
        return entry["camera"]

    def _camera_image_idx(camera: Any) -> Optional[int]:
        for entry in cache_cameras:
            if entry["camera"] is camera:
                return int(entry["image_idx"])
        for entry in camera_entries_full:
            if entry["camera"] is camera:
                return int(entry["image_idx"])
        return None

    def _view_shape_for_camera(camera: Any) -> tuple[int, int]:
        image_idx = _camera_image_idx(camera)
        if image_idx is not None and image_idx in prerendered_frames:
            return tuple(int(v) for v in prerendered_frames[image_idx].shape[:2])
        try:
            rgb = render_rgb_uint8(pipeline, camera)
            return tuple(int(v) for v in rgb.shape[:2])
        except Exception:
            pass
        height = getattr(camera, "height", None)
        width = getattr(camera, "width", None)
        try:
            if height is not None and width is not None:
                h_raw = height.item() if hasattr(height, "item") else height
                w_raw = width.item() if hasattr(width, "item") else width
                return int(h_raw), int(w_raw)
        except Exception:
            pass
        raise RuntimeError("Could not infer refiner target-mask view shape for camera.")

    atlas_projection_cache: Dict[int, Dict[str, np.ndarray]] = {}
    atlas_mode = str(getattr(spec, "refiner_supervision_mode", "diffusion_cache")) == "atlas_distill"
    gaussian_uv_by_id: Dict[int, tuple[float, float]] = {}
    for record in canonical.get("records", []):
        cu = getattr(record, "canonical_uv", None)
        if cu is None or not bool(getattr(record, "canonical_visible", False)):
            continue
        gaussian_uv_by_id[int(record.gaussian_id)] = (float(cu[0]), float(cu[1]))

    def _atlas_projection_for_camera(camera: Any) -> Dict[str, np.ndarray]:
        image_idx = _camera_image_idx(camera)
        cache_key = int(image_idx) if image_idx is not None else id(camera)
        cached = atlas_projection_cache.get(cache_key)
        if cached is not None:
            return cached
        view_shape = _view_shape_for_camera(camera)
        rendered, _coverage, trusted = project_texture_to_view(
            texture=np.asarray(edited_canvas, dtype=np.uint8),
            proxy=proxy,
            camera=camera,
            image_shape=view_shape,
            valid_mask=(np.asarray(canonical_target_mask) > 0).astype(np.uint8) * 255,
            fill_small_holes=True,
            small_hole_radius_px=3,
            trusted_erode_px=1,
            return_trusted_mask=True,
        )
        original = None
        if image_idx is not None:
            original = prerendered_frames.get(int(image_idx))
        if original is None:
            original = render_rgb_uint8(pipeline, camera)
        target = np.asarray(original).copy()
        trusted_bool = trusted > 0
        if np.any(trusted_bool):
            target[trusted_bool] = rendered[trusted_bool]
        payload = {
            "target": target.astype(np.uint8),
            "mask": trusted_bool.astype(np.float32),
            "rendered": rendered.astype(np.uint8),
        }
        atlas_projection_cache[cache_key] = payload
        return payload

    def target_mask_provider(camera: Any) -> np.ndarray:
        if atlas_mode:
            return _atlas_projection_for_camera(camera)["mask"]
        view_shape = _view_shape_for_camera(camera)
        view = project_canonical_mask_to_view(
            camera=camera,
            proxy=proxy,
            canonical_mask=final_mask.astype(np.float32),
            view_shape=view_shape,
        )
        return (view > 0.5).astype(np.float32)

    def render_pre_edit_uint8(camera: Any) -> np.ndarray:
        """Lookup pre-rendered frame by its image_idx via the camera object.

        We rely on the per-entry dict carrying the camera; reverse-lookup
        is by object identity since Nerfstudio cameras don't expose a
        stable hash. The cache only ever calls this for cameras it was
        constructed with, so a linear scan is fine.
        """
        for entry in cache_cameras:
            if entry["camera"] is camera:
                key = int(entry["image_idx"])
                if key in prerendered_frames:
                    return prerendered_frames[key]
        # Fallback: live render. This should not normally happen because
        # the cache only sees cameras we pre-rendered, but a graceful
        # fallback prevents the refiner from crashing if the host
        # accidentally extends the cache list.
        return render_rgb_uint8(pipeline, camera)

    def render_current_tensor(camera: Any):
        return render_view_tensor(pipeline, camera)

    def initial_target_provider(camera: Any) -> np.ndarray:
        return _atlas_projection_for_camera(camera)["target"]

    def residual_score_provider(
        camera: Any,
        residual_np: np.ndarray,
        residual_mask_np: Optional[np.ndarray],
    ) -> np.ndarray:
        model = getattr(pipeline, "model", pipeline)
        n = int(model.gauss_params["means"].shape[0])
        scores = np.zeros(n, dtype=np.float32)
        if residual_np is None or residual_np.size == 0:
            return scores
        residual = np.asarray(residual_np, dtype=np.float32)
        if residual.ndim != 2:
            return scores
        if residual_mask_np is None:
            view_mask = residual > 0.0
        else:
            view_mask = np.asarray(residual_mask_np, dtype=np.float32) > 0.0
            if view_mask.shape != residual.shape:
                view_mask = residual > 0.0
        residual_rgb = np.repeat(residual[..., None], 3, axis=-1)
        uv_residual_rgb, uv_cov = project_view_delta_to_uv(
            camera=camera,
            proxy=proxy,
            view_delta_rgb=residual_rgb,
            view_mask=view_mask,
            uv_size=canonical_target_mask.shape,
            splat_filter="bilinear",
        )
        if not np.any(uv_cov):
            return scores
        uv_residual = uv_residual_rgb[..., 0]
        h, w = uv_residual.shape[:2]
        for gid, (u, v) in gaussian_uv_by_id.items():
            if gid < 0 or gid >= n:
                continue
            if u < 0.0 or v < 0.0 or u >= w or v >= h:
                continue
            ui = int(round(u))
            vi = int(round(v))
            if not uv_cov[vi, ui]:
                continue
            scores[gid] = float(uv_residual[vi, ui])
        return scores

    def editor_fn(
        rgb_target_only: np.ndarray,
        *,
        target_mask: Optional[np.ndarray] = None,
        original_rgb: Optional[np.ndarray] = None,
        image_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Run the spec's editor on a cached pre-edit render at refresh time.

        For the refiner we always use the img2img call site even when
        the original spec asked for inpaint, because the refiner is
        score-function-only - the canonical mask gates writeback in 3D,
        not the 2D editor. Resize to native, run, resize back.
        """
        from src.editing.backends._roi_utils import resize_uint8  # noqa: PLC0415

        h, w = rgb_target_only.shape[:2]
        if "sdxl" in spec.editor_mode or "flux_kontext" in spec.editor_mode:
            native = 1024
        else:
            native = 512
        resized = resize_uint8(rgb_target_only, (native, native), mode="lanczos")
        mask_resized = None
        if target_mask is not None:
            from src.editing.backends._roi_utils import resize_mask01  # noqa: PLC0415

            mask_resized = resize_mask01(target_mask.astype(np.float32), (native, native))
        if bool(getattr(spec, "refiner_target_bank", False)):
            edited = _refiner_dispatch_target_bank(
                spec=spec,
                image_rgb=resized,
                mask01=mask_resized,
                image_idx=image_idx,
            )
        else:
            edited = _refiner_dispatch_diffusion(spec=spec, image_rgb=resized)
        if edited.shape != resized.shape:
            edited = resize_uint8(edited, (native, native), mode="lanczos")
        if mask_resized is not None and str(spec.region_name).lower() in {"face", "full_face", "skin", "face_inclusive"}:
            delta = np.mean(
                np.abs(edited.astype(np.float32) - resized.astype(np.float32)),
                axis=-1,
            )
            masked_delta = float(
                (delta * mask_resized.astype(np.float32)).sum()
                / max(1.0, float(mask_resized.sum()))
            )
            if masked_delta < float(os.environ.get("FACEGS_REFINER_MIN_TARGET_DELTA", "4.0")):
                from src.editing.backends._anchor_view_runner import (  # noqa: PLC0415
                    _complete_full_face_base_delta,
                    _prompt_wants_full_face_base,
                )

                if _prompt_wants_full_face_base(spec.prompt, spec.region_name):
                    repaired_delta = _complete_full_face_base_delta(
                        rendered_full=resized,
                        edited_full=edited,
                        visible=mask_resized > 0.5,
                        view_delta=edited.astype(np.float32) - resized.astype(np.float32),
                    )
                    edited = np.clip(resized.astype(np.float32) + repaired_delta, 0, 255).astype(np.uint8)
                    print(
                        f"[refiner-target] repaired weak full-face target "
                        f"view={image_idx} masked_delta={masked_delta:.3f}",
                        flush=True,
                    )
        return resize_uint8(edited, (w, h), mode="lanczos")

    refiner = IterativeRefiner(
        spec=spec,
        edit_gaussian_ids=edited_gaussian_ids,
        hooks=RefinerHooks(
            editor_fn=editor_fn,
            camera_provider=camera_provider,
            target_mask_provider=target_mask_provider,
            render_pre_edit_uint8=render_pre_edit_uint8,
            render_current_tensor=render_current_tensor,
            cache_cameras=cache_cameras,
            initial_target_provider=initial_target_provider if atlas_mode else None,
            residual_score_provider=residual_score_provider,
            protected_gaussian_ids=set(int(v) for v in protected_gaussian_ids),
        ),
    )
    return refiner.run(pipeline)


def _refiner_dispatch_diffusion(
    *,
    spec: EditSpec,
    image_rgb: np.ndarray,
) -> np.ndarray:
    """Run the spec's diffusion editor on ``image_rgb`` (no-mask img2img path).

    For the refiner we always use the img2img call site even when the
    original spec asked for inpaint, because the refiner is
    score-function-only - the canonical mask gates writeback in 3D, not
    the 2D editor.
    """
    import os

    from src.editing.backends._prompt_templates import amplify  # noqa: PLC0415

    pos, neg = amplify(
        spec.prompt,
        region=spec.region_name,
        mode="img2img",
        enable=bool(spec.prompt_amplify),
    )
    device = os.environ.get("FACEGS_DEVICE", "cuda")
    dtype = os.environ.get("FACEGS_DTYPE", "float16")
    seed = int(spec.seed)

    if "flux_kontext" in spec.editor_mode:
        from src.editing.backends.anchor_view_flux_kontext import (  # noqa: PLC0415
            _default_flux_kontext_dir,
            _run_flux_kontext,
        )

        model_dir = _default_flux_kontext_dir()
        if model_dir is None:
            raise FileNotFoundError("FLUX Kontext model dir not found for refiner.")
        edited = _run_flux_kontext(
            image_rgb,
            pos,
            seed=seed,
            model_dir=model_dir,
            device=device,
            dtype=dtype,
        )
        return edited

    if "sdxl" in spec.editor_mode:
        from src.editing.backends.sdxl_img2img import (  # noqa: PLC0415
            default_sdxl_base_dir,
            run_sdxl_img2img,
        )

        sdxl_dir = default_sdxl_base_dir()
        if sdxl_dir is None:
            raise FileNotFoundError("SDXL base dir not found for refiner.")
        edited, _ = run_sdxl_img2img(
            image_rgb=image_rgb,
            prompt=pos,
            model_dir=sdxl_dir,
            device=device,
            dtype=dtype,
            seed=seed,
            negative_prompt=neg,
        )
        return edited

    # SD1.5 path: img2img without ControlNet (refiner is fast-path only).
    from src.editing.backends.sd15_controlnet_img2img import (  # noqa: PLC0415
        default_sd15_base_dir,
    )

    base_dir = default_sd15_base_dir()
    if base_dir is None:
        raise FileNotFoundError("SD1.5 base dir not found for refiner.")
    # Use diffusers' StableDiffusionImg2ImgPipeline directly here to
    # avoid pulling ControlNet conditioning into the refiner inner loop.
    from PIL import Image  # noqa: PLC0415

    import torch

    pipe = _load_refiner_sd15_img2img_pipe(base_dir=base_dir, device=device, dtype=dtype)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = pipe(
        prompt=pos,
        negative_prompt=neg,
        image=Image.fromarray(image_rgb),
        strength=0.85,
        num_inference_steps=20,
        guidance_scale=7.5,
        generator=gen,
    ).images[0]
    return np.asarray(out.convert("RGB"), dtype=np.uint8)


@lru_cache(maxsize=2)
def _load_refiner_sd15_img2img_pipe(*, base_dir: str, device: str, dtype: str):
    import torch
    from diffusers import (  # noqa: PLC0415
        StableDiffusionImg2ImgPipeline,
        UniPCMultistepScheduler,
    )

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(dtype, torch.float16)
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        base_dir,
        torch_dtype=torch_dtype,
        local_files_only=True,
        safety_checker=None,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)
    return pipe


def _target_bank_score(
    *,
    source: np.ndarray,
    edited: np.ndarray,
    mask01: Optional[np.ndarray],
) -> float:
    """Score a candidate target without averaging candidates.

    Higher is better: strong edit signal inside the projected mask, low
    leakage outside it, and a mild penalty for saturated/degenerate images.
    """
    src = source.astype(np.float32)
    edt = edited.astype(np.float32)
    delta = np.mean(np.abs(edt - src), axis=-1)
    if mask01 is None:
        inside = float(delta.mean())
        outside = 0.0
    else:
        mask = mask01.astype(np.float32)
        inside = float((delta * mask).sum() / max(1.0, float(mask.sum())))
        outside_mask = 1.0 - mask
        outside = float((delta * outside_mask).sum() / max(1.0, float(outside_mask.sum())))
    sat = np.mean((edited <= 2) | (edited >= 253))
    return inside - 0.35 * outside - 12.0 * float(sat)


def _masked_delta_mean(
    *,
    source: np.ndarray,
    edited: np.ndarray,
    mask01: Optional[np.ndarray],
) -> float:
    delta = np.mean(
        np.abs(edited.astype(np.float32) - source.astype(np.float32)),
        axis=-1,
    )
    if mask01 is None:
        return float(delta.mean())
    mask = mask01.astype(np.float32)
    return float((delta * mask).sum() / max(1.0, float(mask.sum())))


def _refiner_dispatch_target_bank(
    *,
    spec: EditSpec,
    image_rgb: np.ndarray,
    mask01: Optional[np.ndarray],
    image_idx: Optional[int],
) -> np.ndarray:
    """Generate a small candidate bank and pick one winner for supervision.

    This is deliberately winner-take-all. Failed or unavailable backends are
    skipped so the high-quality path never loses the dependable IP2P/SD1.5
    supervision just because an experimental model is missing.
    """
    candidates: List[Dict[str, Any]] = []
    members_raw = os.environ.get("FACEGS_TARGET_BANK_MEMBERS", "sd15_img2img,ip2p")
    members = {
        item.strip().lower()
        for item in members_raw.split(",")
        if item.strip()
    }

    def add_candidate(name: str, fn) -> None:
        try:
            edited = fn()
            if edited.shape != image_rgb.shape:
                from src.editing.backends._roi_utils import resize_uint8  # noqa: PLC0415

                edited = resize_uint8(edited, (image_rgb.shape[1], image_rgb.shape[0]))
            masked_delta = _masked_delta_mean(source=image_rgb, edited=edited, mask01=mask01)
            min_delta = float(os.environ.get("FACEGS_TARGET_BANK_MIN_MASKED_DELTA", "4.0"))
            if mask01 is not None and masked_delta < min_delta:
                if str(spec.region_name).lower() in {"face", "full_face", "skin", "face_inclusive"}:
                    from src.editing.backends._anchor_view_runner import (  # noqa: PLC0415
                        _complete_full_face_base_delta,
                        _prompt_wants_full_face_base,
                    )

                    if _prompt_wants_full_face_base(spec.prompt, spec.region_name):
                        repaired_delta = _complete_full_face_base_delta(
                            rendered_full=image_rgb,
                            edited_full=edited,
                            visible=mask01 > 0.5,
                            view_delta=edited.astype(np.float32) - image_rgb.astype(np.float32),
                        )
                        edited = np.clip(
                            image_rgb.astype(np.float32) + repaired_delta,
                            0,
                            255,
                        ).astype(np.uint8)
                        masked_delta = _masked_delta_mean(
                            source=image_rgb,
                            edited=edited,
                            mask01=mask01,
                        )
                if masked_delta < min_delta:
                    print(
                        f"[refiner-target-bank] rejected {name}"
                        f"{'' if image_idx is None else f' view={image_idx}'}: "
                        f"masked_delta={masked_delta:.3f} < {min_delta:.3f}",
                        flush=True,
                    )
                    return
            score = _target_bank_score(source=image_rgb, edited=edited, mask01=mask01)
            candidates.append(
                {
                    "name": name,
                    "score": float(score),
                    "masked_delta": float(masked_delta),
                    "image": edited,
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"[refiner-target-bank] skipped {name}"
                f"{'' if image_idx is None else f' view={image_idx}'}: {exc}",
                flush=True,
            )

    if "sd15_img2img" in members:
        add_candidate("sd15_img2img", lambda: _refiner_dispatch_diffusion(spec=spec, image_rgb=image_rgb))

    def _ip2p_candidate() -> np.ndarray:
        from src.editing.backends._prompt_templates import amplify  # noqa: PLC0415
        from src.editing.backends.ip2p_single_view import _default_ip2p_dir, _run_ip2p  # noqa: PLC0415

        model_dir = _default_ip2p_dir()
        if model_dir is None:
            raise FileNotFoundError("IP2P model dir unavailable")
        pos, _ = amplify(
            spec.prompt,
            region=spec.region_name,
            mode="ip2p",
            enable=bool(spec.prompt_amplify),
        )
        return _run_ip2p(
            image_rgb,
            pos,
            seed=int(spec.seed),
            model_dir=model_dir,
            device=os.environ.get("FACEGS_DEVICE", "cuda"),
            dtype=os.environ.get("FACEGS_DTYPE", "float16"),
            num_inference_steps=int(os.environ.get("FACEGS_TARGET_BANK_IP2P_STEPS", "80")),
            guidance_scale=float(os.environ.get("FACEGS_TARGET_BANK_IP2P_GUIDANCE", "7.5")),
            image_guidance_scale=float(os.environ.get("FACEGS_TARGET_BANK_IP2P_IMAGE_GUIDANCE", "1.5")),
        )

    if "ip2p" in members:
        add_candidate("ip2p", _ip2p_candidate)

    def _flux_candidate() -> np.ndarray:
        import sys
        import torch  # noqa: PLC0415

        flux_py = os.environ.get(
            "FACEGS_FLUX_PY",
            str(scratch_root() / ".conda/envs/facegs-flux/bin/python"),
        )
        has_flux_subprocess = os.path.isfile(flux_py)
        if os.environ.get("FACEGS_ENABLE_FLUX_TARGET_BANK", "0").lower() not in {
            "1",
            "true",
            "yes",
            "on",
        } and not has_flux_subprocess:
            raise RuntimeError(
                "disabled in this Python/torch env; set FACEGS_ENABLE_FLUX_TARGET_BANK=1 "
                "or FACEGS_FLUX_PY to a compatible FLUX env to opt in"
            )
        torch_version = tuple(
            int(part)
            for part in str(torch.__version__).split("+")[0].split(".")[:2]
            if part.isdigit()
        )
        if not has_flux_subprocess and (sys.version_info < (3, 10) or torch_version < (2, 5)):
            raise RuntimeError(
                f"FLUX Kontext requires newer runtime here; python={sys.version.split()[0]} "
                f"torch={torch.__version__}"
            )
        from src.editing.backends._prompt_templates import amplify  # noqa: PLC0415
        from src.editing.backends.anchor_view_flux_kontext import (  # noqa: PLC0415
            _default_flux_kontext_dir,
            _run_flux_kontext,
        )

        model_dir = _default_flux_kontext_dir()
        if model_dir is None:
            raise FileNotFoundError("FLUX Kontext model dir unavailable")
        pos, _ = amplify(
            spec.prompt,
            region=spec.region_name,
            mode="ip2p",
            enable=bool(spec.prompt_amplify),
        )
        return _run_flux_kontext(
            image_rgb,
            pos,
            seed=int(spec.seed),
            model_dir=model_dir,
            device=os.environ.get("FACEGS_DEVICE", "cuda"),
            dtype=os.environ.get("FACEGS_DTYPE", "float16"),
        )

    if "flux_kontext" in members or "flux" in members:
        add_candidate("flux_kontext", _flux_candidate)

    if mask01 is not None and ("brushedit" in members or "brushnet" in members):
        def _brushedit_candidate() -> np.ndarray:
            from src.editing.backends._prompt_templates import amplify  # noqa: PLC0415
            from src.editing.backends.anchor_view_brushedit import (  # noqa: PLC0415
                _default_brushedit_dir,
                _run_brushedit_inpaint,
            )

            model_dir = _default_brushedit_dir()
            if model_dir is None:
                raise FileNotFoundError("BrushEdit model dir unavailable")
            pos, _ = amplify(
                spec.prompt,
                region=spec.region_name,
                mode="inpaint",
                enable=bool(spec.prompt_amplify),
            )
            return _run_brushedit_inpaint(
                image_rgb,
                mask01,
                pos,
                seed=int(spec.seed),
                model_dir=model_dir,
                device=os.environ.get("FACEGS_DEVICE", "cuda"),
                dtype=os.environ.get("FACEGS_DTYPE", "float16"),
            )

        add_candidate("brushedit", _brushedit_candidate)

    if not candidates:
        return _refiner_dispatch_diffusion(spec=spec, image_rgb=image_rgb)
    best = max(candidates, key=lambda item: float(item["score"]))
    print(
        "[refiner-target-bank] "
        f"view={image_idx} selected={best['name']} score={best['score']:.3f} "
        f"masked_delta={best['masked_delta']:.3f} "
        f"candidates={[(c['name'], round(c['score'], 3), round(c['masked_delta'], 3)) for c in candidates]}",
        flush=True,
    )
    return best["image"]
