from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw


BISENET_LABELS = {
    "background": 0,
    "skin": 1,
    "l_brow": 2,
    "r_brow": 3,
    "l_eye": 4,
    "r_eye": 5,
    "eye_g": 6,
    "l_ear": 7,
    "r_ear": 8,
    "ear_r": 9,
    "nose": 10,
    "mouth": 11,
    "u_lip": 12,
    "l_lip": 13,
    "neck": 14,
    "neck_l": 15,
    "cloth": 16,
    "hair": 17,
    "hat": 18,
}

CONSERVATIVE_FACE_LABELS = {
    BISENET_LABELS["skin"],
    BISENET_LABELS["l_brow"],
    BISENET_LABELS["r_brow"],
    BISENET_LABELS["l_eye"],
    BISENET_LABELS["r_eye"],
    BISENET_LABELS["nose"],
    BISENET_LABELS["mouth"],
    BISENET_LABELS["u_lip"],
    BISENET_LABELS["l_lip"],
}

MEDIAPIPE_FACE_OVAL_INDICES = [
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
]


def conservative_face_mask_from_labels(label_map: np.ndarray) -> np.ndarray:
    return np.isin(label_map, list(CONSERVATIVE_FACE_LABELS)).astype(np.uint8)


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return (mask > 0).astype(np.uint8)

    binary = (mask > 0).astype(np.uint8)
    height, width = binary.shape[:2]
    dilated = np.zeros_like(binary)
    offsets = [
        (dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if (dx * dx + dy * dy) <= (radius * radius)
    ]
    for dy, dx in offsets:
        src_y0 = max(0, -dy)
        src_y1 = min(height, height - dy)
        src_x0 = max(0, -dx)
        src_x1 = min(width, width - dx)
        dst_y0 = max(0, dy)
        dst_y1 = min(height, height + dy)
        dst_x0 = max(0, dx)
        dst_x1 = min(width, width + dx)
        if src_y0 >= src_y1 or src_x0 >= src_x1:
            continue
        dilated[dst_y0:dst_y1, dst_x0:dst_x1] = np.maximum(
            dilated[dst_y0:dst_y1, dst_x0:dst_x1],
            binary[src_y0:src_y1, src_x0:src_x1],
        )
    return dilated


def _convex_hull(points: Sequence[Sequence[float]]) -> List[List[float]]:
    pts = sorted({(float(p[0]), float(p[1])) for p in points})
    if len(pts) <= 1:
        return [[p[0], p[1]] for p in pts]

    def cross(origin, a, b):
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    return [[p[0], p[1]] for p in hull]


def landmark_face_mask(image_shape: Sequence[int], landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    height, width = int(image_shape[0]), int(image_shape[1])
    if not landmarks:
        return np.zeros((height, width), dtype=np.uint8)

    selected: Iterable[Sequence[float]]
    if len(landmarks) > max(MEDIAPIPE_FACE_OVAL_INDICES):
        selected = [landmarks[idx] for idx in MEDIAPIPE_FACE_OVAL_INDICES]
    else:
        selected = landmarks

    hull = _convex_hull(selected)
    mask_image = Image.new("L", (width, height), color=0)
    draw = ImageDraw.Draw(mask_image)
    draw.polygon([(float(x), float(y)) for x, y in hull], fill=255)
    return (np.asarray(mask_image) > 0).astype(np.uint8)


def load_sidecar_label_map(image_path: Path) -> Optional[np.ndarray]:
    candidates = [
        image_path.with_suffix(".labels.npy"),
        image_path.with_name(f"{image_path.stem}_labels.npy"),
        image_path.with_name(f"{image_path.stem}_parsing.npy"),
        image_path.with_name(f"{image_path.stem}_parsing.png"),
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        if candidate.suffix == ".npy":
            return np.load(candidate)
        return np.asarray(Image.open(candidate))
    return None


def build_conservative_face_mask(
    image_shape: Sequence[int],
    landmarks: Sequence[Sequence[float]],
    label_map: Optional[np.ndarray] = None,
    mask_mode: str = "union",
    dilation_radius: int = 4,
) -> np.ndarray:
    landmark_mask = landmark_face_mask(image_shape, landmarks)
    label_mask = np.zeros_like(landmark_mask)
    if label_map is not None:
        label_mask = conservative_face_mask_from_labels(label_map)

    if mask_mode == "semantic_labels":
        base_mask = label_mask if int(label_mask.sum()) > 0 else landmark_mask
    elif mask_mode == "landmarks":
        base_mask = landmark_mask
    elif mask_mode == "union":
        if int(label_mask.sum()) > 0:
            base_mask = np.logical_or(label_mask > 0, landmark_mask > 0).astype(np.uint8)
        else:
            base_mask = landmark_mask
    else:
        raise ValueError(f"Unsupported mask_mode '{mask_mode}'.")

    return dilate_mask(base_mask, radius=int(dilation_radius))

