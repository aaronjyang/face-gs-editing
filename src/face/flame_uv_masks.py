from __future__ import annotations
"""External FLAME/VHAP UV mask atlas loading.

This module consumes the externally provided `uv_masks.npz` asset distributed
with VHAP / FLAME tooling. The loader and compatibility checks are original
FaceGS code; the atlas content itself is not vendored here.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Sequence

import cv2
import numpy as np


REQUIRED_FLAME_UV_MASKS = (
    "skin",
    "face",
    "forehead",
    "eye_region",
    "left_eye_region",
    "right_eye_region",
    "left_half",
    "right_half",
    "lips",
    "lip_inside",
    "boundary",
    "eyeballs",
    "irises",
    "sclerae",
    "teeth",
    "nose",
    "hair",
    "scalp",
    "ears",
    "neck",
)


@dataclass(frozen=True)
class FlameUVMaskAtlas:
    source_path: Path
    texture_shape: tuple[int, int]
    masks: Dict[str, np.ndarray]

    def get(self, name: str) -> np.ndarray:
        if name not in self.masks:
            raise KeyError(f"FLAME UV mask atlas does not define '{name}'.")
        return self.masks[name]


def _binary_uint8(mask: np.ndarray) -> np.ndarray:
    return (np.asarray(mask) > 0).astype(np.uint8) * 255


def _resize_mask(mask: np.ndarray, texture_shape: Sequence[int]) -> np.ndarray:
    target_h, target_w = int(texture_shape[0]), int(texture_shape[1])
    if mask.shape[:2] == (target_h, target_w):
        return _binary_uint8(mask)
    resized = cv2.resize(
        _binary_uint8(mask),
        (target_w, target_h),
        interpolation=cv2.INTER_NEAREST,
    )
    return _binary_uint8(resized)


def load_flame_uv_mask_atlas(
    source_path: str | Path,
    texture_shape: Sequence[int],
    required_masks: Sequence[str] = REQUIRED_FLAME_UV_MASKS,
) -> FlameUVMaskAtlas:
    path = Path(source_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"FLAME UV mask atlas does not exist: {path}")

    payload = np.load(path)
    missing = [name for name in required_masks if name not in payload]
    if missing:
        raise ValueError(
            "FLAME UV mask atlas is missing required masks: " + ", ".join(sorted(missing))
        )

    masks = {
        str(name): _resize_mask(np.asarray(payload[name]), texture_shape)
        for name in payload.files
    }
    return FlameUVMaskAtlas(
        source_path=path,
        texture_shape=(int(texture_shape[0]), int(texture_shape[1])),
        masks=masks,
    )


def compute_mask_compatibility_stats(
    atlas: FlameUVMaskAtlas,
    valid_mask: np.ndarray,
) -> Dict[str, float]:
    valid = _binary_uint8(valid_mask) > 0
    skin = atlas.get("skin") > 0
    face = atlas.get("face") > 0

    overlap_skin = np.logical_and(valid, skin)
    overlap_face = np.logical_and(valid, face)
    valid_pixels = int(np.count_nonzero(valid))
    skin_pixels = int(np.count_nonzero(skin))
    face_pixels = int(np.count_nonzero(face))

    return {
        "valid_pixels": float(valid_pixels),
        "skin_pixels": float(skin_pixels),
        "face_pixels": float(face_pixels),
        "skin_over_valid_overlap": float(np.count_nonzero(overlap_skin) / max(valid_pixels, 1)),
        "face_over_valid_overlap": float(np.count_nonzero(overlap_face) / max(valid_pixels, 1)),
        "skin_within_valid_ratio": float(np.count_nonzero(overlap_skin) / max(skin_pixels, 1)),
        "face_within_valid_ratio": float(np.count_nonzero(overlap_face) / max(face_pixels, 1)),
    }


def ensure_mask_compatibility(
    stats: Mapping[str, float],
    min_skin_over_valid_overlap: float = 0.80,
) -> None:
    overlap = float(stats.get("skin_over_valid_overlap", 0.0))
    if overlap < float(min_skin_over_valid_overlap):
        raise ValueError(
            "FLAME UV mask atlas is not compatible with the canonical UV occupancy: "
            f"skin_over_valid_overlap={overlap:.4f} < required {float(min_skin_over_valid_overlap):.4f}"
        )
