#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.face.analysis import MediaPipeFaceAnalyzer, load_image_rgb
from src.face.artifacts import save_face_view_artifacts, write_face_bundle_outputs
from src.face.correspondence import accumulate_gaussian_votes, face_hit_ids_from_projections
from src.face.dataset import load_face_scene_manifest, match_manifest_to_dataset_views
from src.face.projection import project_gaussians
from src.io.paths import resolve_face_bundle_output_layout
from src.ns.camera_utils import get_dataset_cameras, select_fixed_views
from src.ns.gaussian_utils import load_gaussian_centers
from src.ns.load_pipeline import load_ns_pipeline
from src.ns.render_helpers import render_view


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a Milestone 2 face bundle and facial Gaussian subset.")
    parser.add_argument("--load-config", required=True, type=str, help="Path to trained Nerfstudio config.yml")
    parser.add_argument("--scene-manifest", required=True, type=str, help="Path to scene manifest JSON.")
    parser.add_argument("--outdir", required=True, type=str, help="Output artifact directory")
    parser.add_argument("--max-views", type=int, default=None, help="Optional limit on processed views.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output directory if it already exists.")
    parser.add_argument(
        "--min-face-confidence",
        type=float,
        default=0.5,
        help="Minimum MediaPipe face detection confidence for a valid face view.",
    )
    parser.add_argument(
        "--min-gaussian-votes",
        type=int,
        default=2,
        help="Minimum number of face-view hits required to keep a Gaussian in the facial subset.",
    )
    parser.add_argument(
        "--min-face-ratio",
        type=float,
        default=0.4,
        help="Minimum ratio of face hits to visible hits required to keep a Gaussian in the facial subset.",
    )
    parser.add_argument(
        "--mask-mode",
        type=str,
        default="union",
        choices=("union", "semantic_labels", "landmarks"),
        help="How to combine semantic-label and landmark face masks.",
    )
    parser.add_argument(
        "--mask-dilation-radius",
        type=int,
        default=4,
        help="Binary dilation radius applied to the face mask after mask construction.",
    )
    parser.add_argument(
        "--face-hit-radius",
        type=int,
        default=2,
        help="Neighborhood radius, in pixels, used to test whether a projected Gaussian overlaps the face mask.",
    )
    parser.add_argument(
        "--min-face-hit-coverage",
        type=float,
        default=0.15,
        help="Minimum local face-mask overlap ratio required to count a projected Gaussian as a face hit.",
    )
    return parser


def _maybe_subset_views(matched_views: List[Dict[str, Any]], max_views: Optional[int]) -> List[Dict[str, Any]]:
    if max_views is None or max_views >= len(matched_views):
        return matched_views
    indices = select_fixed_views(num_total=len(matched_views), num_requested=max_views)
    return [matched_views[idx] for idx in indices]


def main() -> None:
    args = _build_parser().parse_args()

    config_path = Path(args.load_config).expanduser().resolve()
    manifest_path = Path(args.scene_manifest).expanduser().resolve()

    pipeline = load_ns_pipeline(str(config_path))
    manifest = load_face_scene_manifest(manifest_path)
    camera_entries = get_dataset_cameras(pipeline)
    matched_views = match_manifest_to_dataset_views(camera_entries, manifest)
    matched_views = _maybe_subset_views(matched_views, args.max_views)

    gaussian_centers = load_gaussian_centers(pipeline)
    analyzer = MediaPipeFaceAnalyzer(
        min_face_confidence=args.min_face_confidence,
        mask_mode=args.mask_mode,
        mask_dilation_radius=args.mask_dilation_radius,
    )
    layout = resolve_face_bundle_output_layout(Path(args.outdir).expanduser().resolve(), overwrite=args.overwrite)

    face_views = []
    visible_ids_per_view = []
    face_ids_per_view = []

    try:
        for view in matched_views:
            raw_image_path = Path(view["raw_image_path"]).resolve()
            image = load_image_rgb(raw_image_path)
            analysis = analyzer.analyze(
                image=image,
                image_idx=int(view["image_idx"]),
                source_name=view.get("source_name") or raw_image_path.name,
                raw_image_path=raw_image_path,
                camera_id=view.get("camera_id"),
            )
            view_result = analysis["view_result"]
            mask = analysis["mask"]

            visible_ids: List[int] = []
            face_ids: List[int] = []
            if view_result.valid_face_view:
                rendered = render_view(pipeline, view["camera"])
                depth_map = rendered.get("depth")
                projections = project_gaussians(view["camera"], gaussian_centers, depth_map=depth_map)
                visible_ids, face_ids = face_hit_ids_from_projections(
                    projections,
                    mask,
                    hit_radius=args.face_hit_radius,
                    min_mask_coverage=args.min_face_hit_coverage,
                )
                view_result.gaussian_visible_hits = len(visible_ids)
                view_result.gaussian_face_hits = len(face_ids)

            visible_ids_per_view.append(visible_ids)
            face_ids_per_view.append(face_ids)
            face_views.append(save_face_view_artifacts(layout, image, mask, view_result))
    finally:
        analyzer.close()

    selected_ids, selected_stats = accumulate_gaussian_votes(
        num_gaussians=int(gaussian_centers.shape[0]),
        visible_ids_per_view=visible_ids_per_view,
        face_ids_per_view=face_ids_per_view,
        min_gaussian_votes=args.min_gaussian_votes,
        min_face_ratio=args.min_face_ratio,
    )

    write_face_bundle_outputs(
        layout=layout,
        face_views=face_views,
        selected_gaussian_ids=selected_ids,
        selected_stats=selected_stats,
        load_config=str(config_path),
        scene_manifest_path=str(manifest_path),
        selection_thresholds={
            "min_face_confidence": args.min_face_confidence,
            "min_gaussian_votes": args.min_gaussian_votes,
            "min_face_ratio": args.min_face_ratio,
            "mask_mode": args.mask_mode,
            "mask_dilation_radius": args.mask_dilation_radius,
            "face_hit_radius": args.face_hit_radius,
            "min_face_hit_coverage": args.min_face_hit_coverage,
        },
        num_total_gaussians=int(gaussian_centers.shape[0]),
    )


if __name__ == "__main__":
    main()
