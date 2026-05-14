#!/usr/bin/env python3
"""Build a canonical UV round-trip bundle with mesh-native editability maps."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.face.canonical import select_canonical_anchor
from src.face.canonical_canvas import extract_canonical_appearance
from src.face.dataset import load_face_scene_manifest, match_manifest_to_dataset_views
from src.face.editability import (
    REGION_NAMES,
    EditabilityConfig,
    build_editability_bundle,
)
from src.face.face_parsing import LAPA_LABEL_ORDER, load_face_parser, parse_face_views
from src.face.flame_part_atlas import build_flame_part_atlas, save_uv_part_png
from src.face.mesh_proxy import (
    accumulate_view_semantics_to_uv,
    assign_uv_coordinates,
    build_uv_texture,
    load_face_surface_proxy,
    project_texture_to_view,
    serialize_face_surface_proxy,
)
from src.face.roundtrip import (
    build_roundtrip_visualizations,
    compute_masked_splat_metrics,
    compute_roundtrip_metrics,
    reproject_canonical_to_view,
)
from src.face.semantic_regions import attach_region_membership
from src.face.types import CanonicalGaussianRecord
from src.face.uv_islands import compute_uv_islands
from src.io.image_utils import save_image
from src.io.json_utils import to_jsonable, write_json
from src.io.paths import resolve_canonical_roundtrip_output_layout
from src.ns.camera_utils import get_dataset_cameras
from src.ns.gaussian_utils import load_gaussian_centers
from src.ns.load_pipeline import load_ns_pipeline
from src.ns.training_metadata import summarize_training_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a canonical UV round-trip bundle.")
    parser.add_argument("--load-config", required=True, type=str)
    parser.add_argument("--face-bundle", required=True, type=str)
    parser.add_argument("--scene-manifest", required=True, type=str)
    parser.add_argument("--flame-masks-pkl", required=True, type=str, help="Path to FLAME_masks.pkl.")
    parser.add_argument("--outdir", required=True, type=str)
    parser.add_argument("--canonical-view-idx", type=int, default=None)
    parser.add_argument("--texture-size", type=int, default=512)
    parser.add_argument(
        "--face-parsing-backend",
        type=str,
        default="none",
        choices=("bisenet_lapa", "none"),
        help=(
            "Face parsing backend. Use 'none' to build region masks from FLAME "
            "topology alone (the editing pipeline never needs the parser; it is "
            "only an image-domain refinement layer for thin classes like lips "
            "and brows)."
        ),
    )
    parser.add_argument("--face-parsing-weights", type=str, default=None)
    parser.add_argument("--face-parsing-device", type=str, default="cuda", choices=("cuda", "cpu"))
    parser.add_argument(
        "--face-parsing-softmax-temperature",
        type=float,
        default=0.7,
        help=(
            "Temperature applied to BiSeNet logits before softmax. T < 1 sharpens "
            "thin classes (left_brow/right_brow/upper_lip/lower_lip), raising the "
            "soft-map peak for parser-limited regions; the hard mask is unaffected."
        ),
    )
    parser.add_argument("--entropy-reliable", type=float, default=1.3)
    parser.add_argument("--support-reliable", type=float, default=1.5)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _load_face_bundle(face_bundle_dir: Path) -> Dict[str, Any]:
    with (face_bundle_dir / "face_views.json").open("r", encoding="utf-8") as f:
        face_views_payload = json.load(f)
    with (face_bundle_dir / "face_gaussians.json").open("r", encoding="utf-8") as f:
        face_gaussians_payload = json.load(f)
    return {
        "face_views": face_views_payload["views"],
        "face_gaussians": face_gaussians_payload,
    }


def _valid_face_views(face_views: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    valid = [v for v in face_views if bool(v.get("valid_face_view", False))]
    if not valid:
        raise ValueError("Face bundle does not contain any valid_face_view entries.")
    return valid


def _face_masks_by_key(face_views: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    masks: Dict[str, np.ndarray] = {}
    for view in face_views:
        camera_id = view.get("camera_id")
        key = str(camera_id) if camera_id else f"view_{int(view['image_idx'])}"
        mask_path = view.get("mask_path")
        if mask_path is None:
            continue
        mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        masks[key] = mask.astype(np.uint8)
    return masks


def _support_distribution(records: List[CanonicalGaussianRecord]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for record in records:
        key = str(int(record.support_count))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _records_to_jsonable(records: List[CanonicalGaussianRecord]) -> List[Dict[str, Any]]:
    return [to_jsonable(asdict(record)) for record in records]


def _canvas_stats(canvas_alpha: np.ndarray, face_weight: np.ndarray) -> Dict[str, Any]:
    alpha = canvas_alpha.astype(bool)
    face_bool = face_weight > 0.05
    return {
        "canvas_height": int(alpha.shape[0]),
        "canvas_width": int(alpha.shape[1]),
        "filled_pixels": int(alpha.sum()),
        "face_mask_pixels": int(face_bool.sum()),
        "filled_inside_face_mask_pixels": int(np.logical_and(alpha, face_bool).sum()),
        "hole_pixels": int(np.logical_and(face_bool, ~alpha).sum()),
    }


def _matched_view_maps(matched_views: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_image_idx: Dict[str, Dict[str, Any]] = {}
    by_view_key: Dict[str, Dict[str, Any]] = {}
    for view in matched_views:
        image_idx = view.get("image_idx")
        if image_idx is not None:
            by_image_idx[str(int(image_idx))] = view
        camera_id = view.get("camera_id")
        view_key = str(camera_id) if camera_id else f"view_{int(view['image_idx'])}"
        by_view_key[view_key] = view
    return {"by_image_idx": by_image_idx, "by_view_key": by_view_key}


def _editability_sanity_gate(
    editability: Dict[str, np.ndarray],
    hard_editability: Dict[str, np.ndarray],
    projection_pixels: int,
    num_islands: int,
) -> Dict[str, Any]:
    """Build-time gate.

    The historical gate compared ``soft.max() >= 0.5`` to decide whether a
    region was editable. With a single soft map that is the product of
    structural * parser_term * skin_gate * alpha * conf * reliability *
    seam_factor * (1 - unstable), the peak is naturally bounded well below 1
    even on perfectly editable regions (lips/brows are parser-limited;
    temples sit near the hairline so skin_gate drops). The 0.5 cliff was a
    proxy for "will the runtime ``hard_composite_full_uv`` accept any texel
    in this region", which is the binding question.

    This gate now operates on the **binary** ``hard_editability`` mask, which
    is constructed in ``src.face.editability.build_editability_bundle`` from
    explicit per-pixel structural + reliability + seam + parser predicates.
    A region passes if the hard mask has support >= ``area_floor``. Soft
    statistics (sum, max, pixels_above_0p5) remain in the output for
    diagnostics but no longer trigger failures by themselves.
    """
    checked = [
        "forehead", "central_forehead",
        "cheeks", "left_cheek", "right_cheek",
        "temples", "left_temple", "right_temple",
        "under_eye", "left_under_eye", "right_under_eye",
        "nose", "lips", "chin", "brows",
    ]
    area_floor = max(64, int(round(projection_pixels * 0.002)))
    stats: Dict[str, Any] = {
        "projection_pixels": int(projection_pixels),
        "num_islands": int(num_islands),
        "area_floor": int(area_floor),
    }
    failures: List[str] = []

    for name in checked:
        arr = editability.get(name)
        hard = hard_editability.get(name)
        if arr is None:
            failures.append(f"region '{name}' missing from editability")
            continue
        if hard is None:
            failures.append(f"region '{name}' missing from hard_editability")
            continue
        support = float(arr.sum())
        peak = float(arr.max())
        hard_sum = int(np.count_nonzero(hard > 0))
        stats[f"{name}_sum"] = support
        stats[f"{name}_max"] = peak
        stats[f"{name}_count_above_0p5"] = int(np.count_nonzero(arr > 0.5))
        stats[f"{name}_hard_sum"] = hard_sum
        if hard_sum < area_floor:
            failures.append(
                f"{name} hard editability sum {hard_sum} < floor {area_floor}"
            )

    face_arr = editability.get("face")
    if face_arr is None or not np.any(face_arr > 0.05):
        failures.append("face editability is empty")
    preserve_arr = editability.get("preserve")
    if preserve_arr is None or not np.any(preserve_arr > 0.05):
        failures.append("preserve editability is empty")
    face_hard = hard_editability.get("face")
    if face_hard is None or not np.any(face_hard > 0):
        failures.append("face hard editability is empty")

    return {"passed": not failures, "stats": stats, "failures": failures}


def main() -> None:
    args = _build_parser().parse_args()

    config_path = Path(args.load_config).expanduser().resolve()
    face_bundle_dir = Path(args.face_bundle).expanduser().resolve()
    manifest_path = Path(args.scene_manifest).expanduser().resolve()
    flame_masks_path = Path(args.flame_masks_pkl).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    layout = resolve_canonical_roundtrip_output_layout(outdir, overwrite=args.overwrite)

    pipeline = load_ns_pipeline(str(config_path))
    training_metadata = summarize_training_config(config_path)
    manifest = load_face_scene_manifest(manifest_path)
    camera_entries = get_dataset_cameras(pipeline)
    matched_views = match_manifest_to_dataset_views(camera_entries, manifest)

    bundle = _load_face_bundle(face_bundle_dir)
    face_views = _valid_face_views(bundle["face_views"])
    selected_ids = bundle["face_gaussians"]["selected_gaussian_ids"]
    gaussian_centers = load_gaussian_centers(pipeline)

    anchor = select_canonical_anchor(
        face_views=face_views,
        matched_views=matched_views,
        canonical_view_idx=args.canonical_view_idx,
    )
    face_masks = _face_masks_by_key(face_views)

    if manifest.mesh_path is None:
        raise ValueError("scene_manifest.mesh_path is required for the canonical UV bundle.")
    surface_proxy = load_face_surface_proxy(manifest.mesh_path)
    surface_proxy_meta = serialize_face_surface_proxy(surface_proxy)
    # The canonical builder requires `--flame-masks-pkl`, and `build_flame_part_atlas` below
    # validates that every FLAME-mask vertex index resolves inside this mesh (raising
    # otherwise). By construction, any mesh that completes this script uses FLAME UV
    # topology (5023 FLAME-core vertices + any subject-specific extensions like VHAP
    # `exp2eyes`). Record that topology identity here so the downstream UV layout adapter
    # (`detect_project_uv_layout`) can route correctly instead of falling back to "unknown".
    surface_proxy_meta = {
        **surface_proxy_meta,
        "mesh_topology_type": "flame",
        "topology": "flame",
        "topology_provenance": {
            "source": "build_canonical_roundtrip",
            "flame_masks_pkl": str(flame_masks_path),
            "flame_core_vertex_count": 5023,
            "extra_vertices_beyond_flame_core": int(
                max(0, int(surface_proxy.vertices_xyz.shape[0]) - 5023)
            ),
        },
    }

    uv_data = build_uv_texture(
        face_views=face_views,
        matched_views=matched_views,
        anchor=anchor,
        proxy=surface_proxy,
        texture_size=int(args.texture_size),
        face_masks_by_view_key=face_masks,
    )
    texture_shape = uv_data["texture_rgb"].shape[:2]
    records = assign_uv_coordinates(
        selected_gaussian_ids=selected_ids,
        gaussian_centers=gaussian_centers,
        matched_views=matched_views,
        face_masks_by_view_key=face_masks,
        proxy=surface_proxy,
        texture_shape=texture_shape,
    )
    records = extract_canonical_appearance(records, anchor_image_rgb=uv_data["texture_rgb"])

    atlas = build_flame_part_atlas(
        flame_masks_path=flame_masks_path,
        proxy=surface_proxy,
        texture_shape=texture_shape,
    )
    islands = compute_uv_islands(atlas.face_index_map, seam_radius=3)

    parser = load_face_parser(
        backend=args.face_parsing_backend,
        weights_path=args.face_parsing_weights,
        device=args.face_parsing_device,
        softmax_temperature=float(args.face_parsing_softmax_temperature),
    )
    if parser is not None:
        parsed_views = parse_face_views(parser, face_views)
        parser_uv = accumulate_view_semantics_to_uv(
            parsed_views=parsed_views,
            matched_views=matched_views,
            proxy=surface_proxy,
            texture_shape=texture_shape,
            face_masks_by_view_key=face_masks,
            class_names=LAPA_LABEL_ORDER,
        )
    else:
        # Parser-free build: feed `build_editability_bundle` empty maps. Its
        # helpers (_reliability_map, _skin_gate, _parser_region_term,
        # _unstable_factor) explicitly return broadcastable np.ones((1,1)) /
        # np.zeros((1,1)) sentinels for missing inputs, so region masks fall
        # back to the FLAME-topology structural parts alone. This is the
        # configuration used by the view-space anchor_view_diffusion / IP2P
        # pipeline, which uses canonical region masks only as the hard gate
        # in UV space and does not need image-domain parser refinement.
        parser_uv = {
            "entropy_map": None,
            "support_map": None,
            "probability_maps": {},
        }

    alpha_float = np.clip(uv_data["alpha"].astype(np.float32) / 255.0, 0.0, 1.0)
    confidence_float = np.clip(uv_data["confidence"].astype(np.float32) / 255.0, 0.0, 1.0)
    editability_config = EditabilityConfig(
        entropy_reliable=float(args.entropy_reliable),
        support_reliable=float(args.support_reliable),
    )
    editability_bundle = build_editability_bundle(
        atlas=atlas,
        parser_uv=parser_uv,
        parser_probs=parser_uv["probability_maps"],
        canonical_alpha=alpha_float,
        canonical_confidence=confidence_float,
        islands=islands,
        config=editability_config,
    )

    canonical_editability: Dict[str, np.ndarray] = dict(editability_bundle.editability)
    canonical_hard_editability: Dict[str, np.ndarray] = dict(editability_bundle.hard_editability)

    membership_maps = {name: canonical_editability[name] for name in REGION_NAMES if name in canonical_editability}
    records = attach_region_membership(
        records=records,
        editability=membership_maps,
        proxy=surface_proxy,
        texture_shape=texture_shape,
    )

    canvas_rgba = np.concatenate([uv_data["texture_rgb"], uv_data["alpha"][..., None]], axis=2)
    save_image(canvas_rgba, layout.canonical_canvas_path)
    save_image(uv_data["alpha"], layout.canonical_projection_mask_path)

    face_weight = canonical_editability.get("face", alpha_float)
    face_mask_u8 = (face_weight > 0.05).astype(np.uint8) * 255
    save_image(face_mask_u8, layout.canonical_face_mask_path)

    canvas_holes = np.logical_and(face_weight > 0.05, uv_data["alpha"] == 0).astype(np.uint8) * 255
    save_image(canvas_holes, layout.canonical_canvas_holes_path)

    editability_summary: Dict[str, Any] = {}
    for name, arr in canonical_editability.items():
        save_uv_part_png(arr, layout.editability_dir / f"{name}.png")
        hard = canonical_hard_editability.get(name)
        hard_path = layout.hard_editability_dir / f"{name}.png"
        if hard is not None:
            hard_u8 = np.where(hard > 0, np.uint8(255), np.uint8(0))
            cv2.imwrite(str(hard_path), hard_u8)
        editability_summary[name] = {
            "path": str(layout.editability_dir / f"{name}.png"),
            "hard_path": str(hard_path) if hard is not None else None,
            "sum": float(arr.sum()),
            "max": float(arr.max()),
            "pixels_above_0p5": int(np.count_nonzero(arr > 0.5)),
            "hard_sum": int(np.count_nonzero(hard > 0)) if hard is not None else 0,
        }
    for name, arr in atlas.uv_parts.items():
        save_uv_part_png(arr, layout.parts_dir / f"{name}.png")

    save_image(uv_data["confidence"], layout.root / "canonical_confidence.png")
    save_image(uv_data["reliable_valid_mask"], layout.root / "canonical_reliable_valid.png")
    save_image(uv_data["owner_score_map"], layout.root / "canonical_owner_score.png")
    save_image(uv_data["raw_owner_score_map"], layout.root / "canonical_owner_score_raw.png")
    save_image(uv_data["score_margin_map"], layout.root / "canonical_score_margin.png")
    save_image(uv_data["candidate_count_map"], layout.root / "canonical_candidate_count.png")
    owner_view_map = np.where(uv_data["owner_view_map"] >= 0, uv_data["owner_view_map"] + 1, 0).astype(np.uint8)
    save_image(owner_view_map, layout.root / "canonical_owner_view.png")

    if parser_uv.get("entropy_map") is not None and parser_uv.get("support_map") is not None:
        entropy_u16 = np.clip(parser_uv["entropy_map"] / 3.0 * 65535.0, 0, 65535).astype(np.uint16)
        support_u16 = np.clip(
            parser_uv["support_map"]
            / max(float(parser_uv["support_map"].max()), 1.0)
            * 65535.0,
            0,
            65535,
        ).astype(np.uint16)
        cv2.imwrite(str(layout.root / "parser_entropy.png"), entropy_u16)
        cv2.imwrite(str(layout.root / "parser_support.png"), support_u16)

    projection_pixels = int(np.count_nonzero(uv_data["alpha"] > 0))
    editability_gate = _editability_sanity_gate(
        editability=canonical_editability,
        hard_editability=canonical_hard_editability,
        projection_pixels=projection_pixels,
        num_islands=islands.num_islands,
    )

    parsing_meta = {
        "face_parsing_backend": str(args.face_parsing_backend),
        "face_parsing_weights": str(Path(args.face_parsing_weights).expanduser().resolve()) if args.face_parsing_weights else None,
        "parsing_thresholds": {
            "entropy_reliable": float(args.entropy_reliable),
            "support_reliable": float(args.support_reliable),
            "softmax_temperature": float(args.face_parsing_softmax_temperature),
        },
        "editability_thresholds": {
            "parser_brow_floor": float(editability_config.parser_brow_floor),
            "parser_lips_floor": float(editability_config.parser_lips_floor),
            "hard_structural_floor": float(editability_config.hard_structural_floor),
            "hard_alpha_floor": float(editability_config.hard_alpha_floor),
            "hard_conf_floor": float(editability_config.hard_conf_floor),
            "hard_reliability_floor": float(editability_config.hard_reliability_floor),
            "hard_seam_ceiling": float(editability_config.hard_seam_ceiling),
            "hard_unstable_ceiling": float(editability_config.hard_unstable_ceiling),
            "hard_parser_floor": float(editability_config.hard_parser_floor),
            "hard_skin_floor": float(editability_config.hard_skin_floor),
        },
    }

    write_json(
        layout.canonical_anchor_path,
        {
            **to_jsonable(anchor.__dict__),
            "canonical_backend": "uv_mesh",
            "coordinate_space": "uv_texture_pixels",
            "texture_size": int(args.texture_size),
        },
    )
    write_json(
        layout.canonical_meta_path,
        {
            "canonical_backend": "uv_mesh",
            "texture_size": int(args.texture_size),
            "training_metadata": training_metadata,
            "flame_masks_pkl": str(flame_masks_path),
            "editability_summary": editability_summary,
            "canonical_editability_gate": editability_gate,
            "surface_proxy": surface_proxy_meta,
            # Top-level topology / UV layout identity for `detect_project_uv_layout`. These
            # mirror `surface_proxy.mesh_topology_type` and are surfaced at top-level so the
            # UV layout adapter can find them via either lookup path.
            "mesh_topology_type": "flame",
            "uv_layout": "flame",
            "uv_coordinate_convention": "image_y_down",
            "uv_texture_views": uv_data.get("per_view_meta", []),
            "uv_texture_strategy": uv_data.get("uv_texture_strategy"),
            "uv_islands": {"num_islands": islands.num_islands},
            **parsing_meta,
        },
    )
    write_json(
        layout.canonical_mapping_path,
        {
            "canonical_backend": "uv_mesh",
            "texture_size": int(args.texture_size),
            "crop_xyxy": [0, 0, int(texture_shape[1]), int(texture_shape[0])],
            "records": _records_to_jsonable(records),
        },
    )

    view_metrics: List[Dict[str, Any]] = []
    per_gaussian_error_accum: Dict[int, List[float]] = {int(r.gaussian_id): [] for r in records}
    matched_view_maps = _matched_view_maps(matched_views)

    for face_view in face_views:
        camera_id = face_view.get("camera_id")
        view_key = str(camera_id) if camera_id else f"view_{int(face_view['image_idx'])}"
        view = matched_view_maps["by_view_key"].get(view_key)
        if view is None:
            view = matched_view_maps["by_image_idx"].get(str(int(face_view["image_idx"])))
        if view is None:
            raise KeyError(f"Could not align face bundle view {view_key} to a dataset camera entry.")
        image_rgb = np.asarray(Image.open(face_view["raw_image_path"]).convert("RGB"))
        mask_path = face_view.get("mask_path")
        if mask_path is None:
            raise FileNotFoundError(f"Missing mask_path for view {view_key}")
        face_mask = (np.asarray(Image.open(mask_path).convert("L")) > 0).astype(np.uint8)

        point_reprojection = reproject_canonical_to_view(
            records=records, view_key=view_key, image_shape=image_rgb.shape[:2], splat_radius=3,
        )
        reprojection_rgb, coverage_mask = project_texture_to_view(
            texture=uv_data["texture_rgb"],
            proxy=surface_proxy,
            camera=view["camera"],
            image_shape=image_rgb.shape[:2],
            valid_mask=uv_data["alpha"],
        )
        point_metrics = compute_roundtrip_metrics(
            image_rgb=image_rgb,
            face_mask=face_mask,
            gaussian_samples=point_reprojection["gaussian_samples"],
        )
        splat_metrics = compute_masked_splat_metrics(
            image_rgb=image_rgb,
            reprojection_rgb=reprojection_rgb,
            face_mask=face_mask,
            coverage_mask=(coverage_mask > 0).astype(np.uint8),
        )
        visuals = build_roundtrip_visualizations(
            image_rgb=image_rgb,
            reprojection_rgb=reprojection_rgb,
            face_mask=face_mask,
            bbox_xyxy=face_view.get("bbox_xyxy") or [0, 0, image_rgb.shape[1], image_rgb.shape[0]],
        )
        save_image(reprojection_rgb, layout.reprojections_dir / f"{view_key}.png")
        save_image(visuals["comparison"], layout.comparisons_dir / f"{view_key}.png")
        save_image(visuals["heatmap"], layout.heatmaps_dir / f"{view_key}.png")

        for sample in point_metrics["per_gaussian"]:
            if sample.get("l1") is None:
                continue
            per_gaussian_error_accum[int(sample["gaussian_id"])].append(float(sample["l1"]))

        view_metrics.append(
            {
                "view_key": view_key,
                "camera_id": camera_id,
                "image_idx": int(face_view["image_idx"]),
                "point_metrics": point_metrics,
                "splat_metrics": splat_metrics,
                "bbox_xyxy": face_view.get("bbox_xyxy"),
            }
        )

    def _mean_from_view(metric_key: str, nested_key: str) -> Optional[float]:
        values = [
            item[metric_key].get(nested_key)
            for item in view_metrics
            if item[metric_key].get(nested_key) is not None
        ]
        return float(np.mean(values)) if values else None

    summary = {
        "canonical_backend": "uv_mesh",
        "texture_size": int(args.texture_size),
        "config_path": str(config_path),
        "face_bundle_dir": str(face_bundle_dir),
        "scene_manifest_path": str(manifest_path),
        "flame_masks_pkl": str(flame_masks_path),
        "training_metadata": training_metadata,
        "anchor": to_jsonable(anchor.__dict__),
        "canvas_stats": _canvas_stats(uv_data["alpha"], face_weight),
        "surface_proxy": surface_proxy_meta,
        **parsing_meta,
        "support_distribution": _support_distribution(records),
        "num_selected_gaussians": len(records),
        "num_views": len(view_metrics),
        "view_metrics": view_metrics,
        "canonical_editability_gate": editability_gate,
        "global_metrics": {
            "mean_coverage_ratio_face_pixels_across_views": _mean_from_view("splat_metrics", "coverage_ratio_face_pixels"),
            "mean_hole_ratio_face_pixels_across_views": _mean_from_view("splat_metrics", "hole_ratio_face_pixels"),
            "mean_splat_l1_face_mask_all_across_views": _mean_from_view("splat_metrics", "mean_l1_face_mask_all"),
            "mean_splat_l1_face_mask_covered_across_views": _mean_from_view("splat_metrics", "mean_l1_face_mask_covered"),
            "mean_point_l1_across_views": _mean_from_view("point_metrics", "mean_l1"),
        },
    }
    write_json(layout.roundtrip_summary_path, summary)

    stale_sam_dir = layout.root / "canonical_editability_sam"
    if stale_sam_dir.exists():
        shutil.rmtree(stale_sam_dir)
        print(f"[canonical] removed stale SAM mask directory: {stale_sam_dir}")

    if not editability_gate["passed"]:
        raise ValueError(
            "Canonical editability gate failed: " + "; ".join(editability_gate["failures"])
        )


if __name__ == "__main__":
    main()
