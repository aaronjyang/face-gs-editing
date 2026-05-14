from dataclasses import dataclass
from pathlib import Path
import shutil


@dataclass(frozen=True)
class FaceBundleOutputLayout:
    root: Path
    masks_dir: Path
    landmarks_dir: Path
    overlays_dir: Path
    crops_dir: Path
    face_views_path: Path
    face_gaussians_path: Path
    qc_contact_sheet_path: Path


@dataclass(frozen=True)
class CanonicalRoundtripOutputLayout:
    root: Path
    reprojections_dir: Path
    comparisons_dir: Path
    heatmaps_dir: Path
    editability_dir: Path
    hard_editability_dir: Path
    parts_dir: Path
    canonical_anchor_path: Path
    canonical_mapping_path: Path
    canonical_meta_path: Path
    canonical_canvas_path: Path
    canonical_projection_mask_path: Path
    canonical_face_mask_path: Path
    canonical_canvas_holes_path: Path
    roundtrip_summary_path: Path
    roundtrip_3d_diagnostic_path: Path


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def prepare_clean_outdir(outdir: Path, overwrite: bool) -> Path:
    if outdir.exists():
        if not overwrite and any(outdir.iterdir()):
            raise FileExistsError(
                f"Output directory '{outdir}' already exists and is not empty. "
                "Use --overwrite to replace it."
            )
        if overwrite:
            shutil.rmtree(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


def resolve_face_bundle_output_layout(outdir: Path, overwrite: bool = False) -> FaceBundleOutputLayout:
    root = prepare_clean_outdir(outdir, overwrite=overwrite)
    masks_dir = ensure_dir(root / "masks")
    landmarks_dir = ensure_dir(root / "landmarks")
    overlays_dir = ensure_dir(root / "overlays")
    crops_dir = ensure_dir(root / "crops")
    return FaceBundleOutputLayout(
        root=root,
        masks_dir=masks_dir,
        landmarks_dir=landmarks_dir,
        overlays_dir=overlays_dir,
        crops_dir=crops_dir,
        face_views_path=root / "face_views.json",
        face_gaussians_path=root / "face_gaussians.json",
        qc_contact_sheet_path=root / "qc_contact_sheet.png",
    )


@dataclass(frozen=True)
class SceneEditRenderLayout:
    root: Path
    baseline_renders_dir: Path
    edited_renders_dir: Path
    reference_images_dir: Path
    diff_dir: Path
    face_diff_dir: Path
    face_crops_dir: Path
    contact_sheet_path: Path
    render_summary_path: Path
    render_summary_md_path: Path
    edited_scene_state_path: Path


def resolve_scene_edit_render_layout(
    outdir: Path,
    overwrite: bool = False,
) -> SceneEditRenderLayout:
    root = prepare_clean_outdir(outdir, overwrite=overwrite)
    return SceneEditRenderLayout(
        root=root,
        baseline_renders_dir=ensure_dir(root / "baseline_renders"),
        edited_renders_dir=ensure_dir(root / "edited_renders"),
        reference_images_dir=ensure_dir(root / "reference_images"),
        diff_dir=ensure_dir(root / "diff"),
        face_diff_dir=ensure_dir(root / "face_diff"),
        face_crops_dir=ensure_dir(root / "face_crops"),
        contact_sheet_path=root / "contact_sheet.png",
        render_summary_path=root / "render_summary.json",
        render_summary_md_path=root / "render_summary.md",
        edited_scene_state_path=root / "edited_scene_state.json",
    )


@dataclass(frozen=True)
class TextEditRenderLayout:
    root: Path
    canonical_before_path: Path
    canonical_after_path: Path
    canonical_diff_path: Path
    canonical_projection_mask_path: Path
    canonical_face_mask_path: Path
    canonical_target_mask_path: Path
    baseline_renders_dir: Path
    edited_renders_dir: Path
    reference_images_dir: Path
    diff_dir: Path
    face_diff_dir: Path
    face_crops_dir: Path
    projected_targets_dir: Path
    contact_sheet_path: Path
    prompt_meta_path: Path
    render_summary_path: Path
    render_summary_md_path: Path
    edited_scene_state_path: Path


def resolve_text_edit_render_layout(
    outdir: Path,
    overwrite: bool = False,
) -> TextEditRenderLayout:
    root = prepare_clean_outdir(outdir, overwrite=overwrite)
    return TextEditRenderLayout(
        root=root,
        canonical_before_path=root / "canonical_before.png",
        canonical_after_path=root / "canonical_after.png",
        canonical_diff_path=root / "canonical_diff.png",
        canonical_projection_mask_path=root / "canonical_projection_mask.png",
        canonical_face_mask_path=root / "canonical_face_mask.png",
        canonical_target_mask_path=root / "canonical_target_mask.png",
        baseline_renders_dir=ensure_dir(root / "baseline_renders"),
        edited_renders_dir=ensure_dir(root / "edited_renders"),
        reference_images_dir=ensure_dir(root / "reference_images"),
        diff_dir=ensure_dir(root / "diff"),
        face_diff_dir=ensure_dir(root / "face_diff"),
        face_crops_dir=ensure_dir(root / "face_crops"),
        projected_targets_dir=ensure_dir(root / "projected_targets"),
        contact_sheet_path=root / "contact_sheet.png",
        prompt_meta_path=root / "prompt_meta.json",
        render_summary_path=root / "render_summary.json",
        render_summary_md_path=root / "render_summary.md",
        edited_scene_state_path=root / "edited_scene_state.json",
    )


def resolve_canonical_roundtrip_output_layout(
    outdir: Path,
    overwrite: bool = False,
) -> CanonicalRoundtripOutputLayout:
    root = prepare_clean_outdir(outdir, overwrite=overwrite)
    reprojections_dir = ensure_dir(root / "reprojections")
    comparisons_dir = ensure_dir(root / "comparisons")
    heatmaps_dir = ensure_dir(root / "heatmaps")
    editability_dir = ensure_dir(root / "canonical_editability")
    hard_editability_dir = ensure_dir(root / "canonical_editability_hard")
    parts_dir = ensure_dir(root / "canonical_parts")
    return CanonicalRoundtripOutputLayout(
        root=root,
        reprojections_dir=reprojections_dir,
        comparisons_dir=comparisons_dir,
        heatmaps_dir=heatmaps_dir,
        editability_dir=editability_dir,
        hard_editability_dir=hard_editability_dir,
        parts_dir=parts_dir,
        canonical_anchor_path=root / "canonical_anchor.json",
        canonical_mapping_path=root / "canonical_mapping.json",
        canonical_meta_path=root / "canonical_meta.json",
        canonical_canvas_path=root / "canonical_canvas.png",
        canonical_projection_mask_path=root / "canonical_projection_mask.png",
        canonical_face_mask_path=root / "canonical_face_mask.png",
        canonical_canvas_holes_path=root / "canonical_canvas_holes.png",
        roundtrip_summary_path=root / "roundtrip_summary.json",
        roundtrip_3d_diagnostic_path=root / "roundtrip_3d_diagnostic.png",
    )


