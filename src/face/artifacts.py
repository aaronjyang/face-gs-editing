from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
from PIL import Image, ImageColor, ImageDraw

from src.face.types import FaceViewResult, GaussianVoteStats
from src.io.image_utils import save_image
from src.io.json_utils import to_jsonable, write_json
from src.io.paths import FaceBundleOutputLayout
from src.viz.contact_sheet import make_contact_sheet


def _mask_to_png(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(np.uint8) > 0).astype(np.uint8) * 255


def _crop_bounds(bbox_xyxy: Optional[Sequence[int]], image_shape: Sequence[int], padding_ratio: float = 0.15) -> Sequence[int]:
    height, width = int(image_shape[0]), int(image_shape[1])
    if bbox_xyxy is None:
        return (0, 0, width, height)
    x0, y0, x1, y1 = [int(v) for v in bbox_xyxy]
    pad_x = int((x1 - x0) * padding_ratio)
    pad_y = int((y1 - y0) * padding_ratio)
    return (
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(width, x1 + pad_x),
        min(height, y1 + pad_y),
    )


def save_face_view_artifacts(
    layout: FaceBundleOutputLayout,
    image: np.ndarray,
    mask: np.ndarray,
    view_result: FaceViewResult,
) -> FaceViewResult:
    stem = f"{view_result.image_idx:03d}"
    mask_path = layout.masks_dir / f"{stem}.png"
    landmarks_path = layout.landmarks_dir / f"{stem}.json"
    overlay_path = layout.overlays_dir / f"{stem}.png"
    crop_path = layout.crops_dir / f"{stem}.png"

    save_image(_mask_to_png(mask), mask_path)
    write_json(
        landmarks_path,
        {
            "image_idx": view_result.image_idx,
            "source_name": view_result.source_name,
            "camera_id": view_result.camera_id,
            "bbox_xyxy": view_result.bbox_xyxy,
            "landmarks": view_result.landmarks,
            "face_confidence": view_result.face_confidence,
        },
    )

    overlay = Image.fromarray(image.astype(np.uint8)).convert("RGBA")
    overlay_mask = Image.new("RGBA", overlay.size, color=(0, 0, 0, 0))
    mask_rgba = Image.new("RGBA", overlay.size, color=(50, 220, 120, 90))
    overlay_mask.paste(mask_rgba, mask=Image.fromarray(_mask_to_png(mask)))
    composed = Image.alpha_composite(overlay, overlay_mask)
    draw = ImageDraw.Draw(composed)

    if view_result.bbox_xyxy is not None:
        draw.rectangle(view_result.bbox_xyxy, outline=ImageColor.getrgb("cyan"), width=3)
    for x, y in view_result.landmarks:
        draw.ellipse((x - 1.5, y - 1.5, x + 1.5, y + 1.5), fill=ImageColor.getrgb("red"))

    composed.convert("RGB").save(overlay_path)

    x0, y0, x1, y1 = _crop_bounds(view_result.bbox_xyxy, image.shape[:2])
    crop = Image.fromarray(image.astype(np.uint8)).crop((x0, y0, x1, y1))
    crop.save(crop_path)

    view_result.mask_path = str(mask_path)
    view_result.landmarks_path = str(landmarks_path)
    view_result.overlay_path = str(overlay_path)
    view_result.crop_path = str(crop_path)
    return view_result


def write_face_bundle_outputs(
    layout: FaceBundleOutputLayout,
    face_views: Sequence[FaceViewResult],
    selected_gaussian_ids: Sequence[int],
    selected_stats: Sequence[GaussianVoteStats],
    load_config: str,
    scene_manifest_path: str,
    selection_thresholds: Dict[str, Any],
    num_total_gaussians: int,
) -> None:
    write_json(
        layout.face_views_path,
        {
            "load_config": load_config,
            "scene_manifest": scene_manifest_path,
            "views": [to_jsonable(view.__dict__) for view in face_views],
        },
    )
    write_json(
        layout.face_gaussians_path,
        {
            "load_config": load_config,
            "scene_manifest": scene_manifest_path,
            "num_total_gaussians": num_total_gaussians,
            "num_selected": len(selected_gaussian_ids),
            "selected_gaussian_ids": list(selected_gaussian_ids),
            "selection_thresholds": selection_thresholds,
            "num_valid_views": sum(1 for view in face_views if view.valid_face_view),
            "vote_stats": [to_jsonable(stat.__dict__) for stat in selected_stats],
        },
    )
    overlay_paths = [view.overlay_path for view in face_views if view.overlay_path]
    if overlay_paths:
        make_contact_sheet(overlay_paths, layout.qc_contact_sheet_path, columns=4, padding=12)
